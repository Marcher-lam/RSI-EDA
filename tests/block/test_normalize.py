"""D08: normalize the official raw DRC report with the frozen parser order."""

import json
import re
import sys
from pathlib import Path

from rsi_eda.block.normalize import OfficialReport, normalize_block

SCRIPT = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block2 = layout.create_cell("Block2")
p0 = pya.Polygon([pya.Point(4000, 4000), pya.Point(4000, 8000), pya.Point(8000, 8000), pya.Point(8000, 4000)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(40, 0))).insert(p0)
layout.write("../gds/Block2.gds")
"""

RAW = """<?xml version="1.0" encoding="UTF-8"?>
<report-database>
  <top-cell>Block2</top-cell>
  <categories>
    <category><name>'M1.S.1'</name><description>spacing</description></category>
    <category><name>'M4.AUX.1'</name><description>aux</description></category>
  </categories>
  <items>
    <item><category>'M1.S.1'</category><values><value>edge-pair: (0.0,0.0;0.0,2.0)/(0.5,0.0;0.5,2.0)</value></values></item>
    <item><category>'M1.S.1'</category><values><value>edge-pair: (0.5,0.0;0.5,2.0)/(0.0,0.0;0.0,2.0)</value></values></item>
    <item><category>'M1.S.1'</category><values><value>edge-pair: (1.0,0.0;1.0,2.0)/(1.5,0.0;1.5,2.0)</value></values></item>
    <item><category>'M4.AUX.1'</category><values><value>edge-pair: (1.0,1.0;1.0,1.0)/(1.0,1.0;1.0,1.0)</value></values></item>
  </items>
</report-database>
"""


def _um(value: str) -> int:
    return int(round(float(value) * 4000))


def _point(token: str) -> list[int]:
    x, y = token.split(",")
    return [_um(x), _um(y)]


def _edge(text: str) -> list[int]:
    body = text.strip().lstrip("(").rstrip(")")
    left, right = body.split(";")
    a, b = _point(left), _point(right)
    return [a[0], a[1], b[0], b[1]]


def _canonical_edge(edge: list[int]) -> list[int]:
    return edge if (edge[0], edge[1]) <= (edge[2], edge[3]) else [edge[2], edge[3], edge[0], edge[1]]


def _key(v: dict[str, object]) -> str:
    if "type" not in v or "bbox" not in v:
        raise ValueError("violation has no position key")
    copy = dict(v)
    edges = copy.get("edges")
    if isinstance(edges, list):
        canon = sorted(_canonical_edge(e) for e in edges) if copy.get("type") == "edge_pair" else [_canonical_edge(e) for e in edges]
        copy["edges"] = canon
    return str(json.dumps(copy, sort_keys=True))


class ControlledParser:
    """Faithful stand-in for evaluator/process_klayout_reports.py."""

    def parse_lyrpt(self, path: str) -> dict[str, object]:
        import xml.etree.ElementTree as ET

        root = ET.parse(path).getroot()
        top = root.findtext("top-cell") or ""
        descriptions = {
            (cat.findtext("name") or "").strip("'"): (cat.findtext("description") or "")
            for cat in root.findall("categories/category")
        }
        violations: dict[str, list[dict[str, object]]] = {}
        items = root.find("items")
        if items is not None:
            for item in items.findall("item"):
                category = (item.findtext("category") or "").strip("'")
                for value in item.findall("values/value"):
                    text = (value.text or "").strip()
                    try:
                        if text.startswith("edge-pair:"):
                            body = text[len("edge-pair:"):].strip()
                            parts = re.split(r"[/|](?=\()", body)
                            edge1, edge2 = _edge(parts[0]), _edge(parts[1])
                            violation: dict[str, object] = {
                                "type": "edge_pair",
                                "edges": [edge1, edge2],
                                "bbox": [
                                    min(edge1[0::2] + edge2[0::2]),
                                    min(edge1[1::2] + edge2[1::2]),
                                    max(edge1[0::2] + edge2[0::2]),
                                    max(edge1[1::2] + edge2[1::2]),
                                ],
                            }
                        else:
                            raise ValueError("unsupported geometry")
                    except ValueError as exc:
                        print(
                            f"WARNING: Could not parse geometry in {path!r} "
                            f"for rule {category!r}: {exc}",
                            file=sys.stderr,
                        )
                        continue
                    violations.setdefault(category, []).append(violation)
        return {
            "top_cell": top,
            "description_map": descriptions,
            "violations_by_rule": violations,
        }

    def build_drc_json(
        self, parsed: dict[str, object], case_name: str, design_type: str
    ) -> dict[str, object]:
        by_rule = parsed["violations_by_rule"]
        assert isinstance(by_rule, dict)
        descriptions = parsed["description_map"]
        assert isinstance(descriptions, dict)
        rules: dict[str, object] = {}
        total = 0
        for rule, violations in by_rule.items():
            assert isinstance(violations, list)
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

    def apply_dot_to_polygon_lookup(self, data: dict[str, object], script: str) -> int:
        text = Path(script).read_text()
        source = text
        polygons: dict[str, list[tuple[int, int]]] = {}
        for match in re.finditer(
            r"^(p\d+) = pya\.Polygon\(\[(.*)\]\)$", source, re.MULTILINE
        ):
            polygons[match.group(1)] = [
                (int(x), int(y))
                for x, y in re.findall(r"pya\.Point\((-?\d+),\s*(-?\d+)\)", match.group(2))
            ]
        placements: list[tuple[int, str]] = [
            (int(layer), poly)
            for layer, poly in re.findall(
                r"\.shapes\(layout\.layer\(pya\.LayerInfo\((\d+),\s*\d+\)\)\)\.insert\((p\d+)\)",
                source,
            )
        ]
        layer_polygons: dict[int, list[list[tuple[int, int]]]] = {}
        for layer, poly in placements:
            layer_polygons.setdefault(layer, []).append(polygons[poly])
        rules = data["rules"]
        assert isinstance(rules, dict)
        fixed = 0
        for rule, info in rules.items():
            assert isinstance(info, dict)
            layer = 40 if rule.startswith("M4.") else 0
            for v in info["violations"]:
                assert isinstance(v, dict)
                bbox = v["bbox"]
                assert isinstance(bbox, list)
                if bbox[2] - bbox[0] != 0 or bbox[3] - bbox[1] != 0:
                    continue
                for vertices in layer_polygons.get(layer, []):
                    if (bbox[0], bbox[1]) in vertices:
                        xs = [p[0] for p in vertices]
                        ys = [p[1] for p in vertices]
                        v["type"] = "polygon"
                        v["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
                        v.pop("edges", None)
                        fixed += 1
                        break
        return fixed

    def dedupe_violations(self, data: dict[str, object]) -> int:
        rules = data["rules"]
        assert isinstance(rules, dict)
        removed = 0
        for info in rules.values():
            assert isinstance(info, dict)
            seen = set()
            kept = []
            for v in info["violations"]:
                key = self._violation_dedupe_key(v)
                if key in seen:
                    removed += 1
                    continue
                seen.add(key)
                kept.append(v)
            info["violations"] = kept
            info["violation_count"] = len(kept)
        data["total_violations"] = sum(
            int(info["violation_count"]) for info in rules.values()
        )
        return removed

    def _violation_dedupe_key(self, v: dict[str, object]) -> str:
        return _key(v)


def test_dac_dedupe_order(tmp_path: Path) -> None:
    raw = tmp_path / "Block2.lyrpt"
    raw.write_text(RAW)
    script = tmp_path / "Block2.py"
    script.write_text(SCRIPT)

    report = normalize_block(raw, script, "Block2", ControlledParser())

    assert isinstance(report, OfficialReport)
    assert report.status == "OK"
    assert report.reason == ""
    assert dict(report.raw_counts) == {"M1.S.1": 3, "M4.AUX.1": 1}
    assert dict(report.official_counts) == {"M1.S.1": 2, "M4.AUX.1": 1}
    assert report.total == 3
    assert report.removed_duplicates == 1
    assert report.fixed_dots == 1
    assert len(report.positions) == 3
    for rule, key, multiplicity in report.positions:
        assert multiplicity == 1
        assert rule in ("M1.S.1", "M4.AUX.1") and key
    polygon_entries = [v for v in report.violations if v.rule == "M4.AUX.1"]
    assert len(polygon_entries) == 1
    assert polygon_entries[0].violation_type == "polygon"
    assert polygon_entries[0].bbox == (4000, 4000, 8000, 8000)


class FailingKeyParser(ControlledParser):
    def _violation_dedupe_key(self, v: dict[str, object]) -> str:
        raise ValueError("bad violation")


class DroppingParser(ControlledParser):
    """Drops a rule's positions after dedupe while keeping declared counts."""

    def dedupe_violations(self, data: dict[str, object]) -> int:
        removed = super().dedupe_violations(data)
        rules = data["rules"]
        assert isinstance(rules, dict)
        info = rules["M1.S.1"]
        assert isinstance(info, dict)
        info["violations"] = []
        return removed


def test_dac_parser_warning(tmp_path: Path) -> None:
    script = tmp_path / "Block2.py"
    script.write_text(SCRIPT)

    def run(name: str, text: str, parser: object | None = None) -> OfficialReport:
        raw = tmp_path / f"{name}.lyrpt"
        raw.write_text(text)
        report = normalize_block(
            raw,
            script,
            "Block2",
            parser if parser is not None else ControlledParser(),  # type: ignore[arg-type]
        )
        assert report.raw_sha256 == __import__("hashlib").sha256(raw.read_bytes()).hexdigest()
        assert report.status != "OK"
        return report

    warned = RAW.replace(
        "</values></item>\n    <item><category>'M1.S.1'</category><values><value>edge-pair: (0.5",
        "<value>garbage</value></values></item>\n    <item><category>'M1.S.1'</category><values><value>edge-pair: (0.5",
        1,
    )
    report = run("warned", warned)
    assert report.status == "UNVERIFIED"
    assert "warning" in report.reason.lower()

    missing_values = RAW.replace(
        "<item><category>'M1.S.1'</category><values><value>edge-pair: (1.0,0.0;1.0,2.0)/(1.5,0.0;1.5,2.0)</value></values></item>",
        "<item><category>'M1.S.1'</category><values></values></item>",
    )
    report = run("missing_values", missing_values)
    assert "values" in report.reason

    missing_category = RAW.replace("'M4.AUX.1'</category><values>", "'M9.S.9'</category><values>")
    report = run("missing_category", missing_category)
    assert "category" in report.reason

    report = run("bad_key", RAW, FailingKeyParser())
    assert "position key" in report.reason

    dropped = run("dropped", RAW, DroppingParser())
    assert "count" in dropped.reason.lower() or "position" in dropped.reason.lower()
