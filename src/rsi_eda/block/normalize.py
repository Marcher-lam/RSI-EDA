"""D08: normalize the official raw DRC report with the frozen parser order."""

import io
from collections import Counter
from contextlib import redirect_stderr
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol
from xml.etree import ElementTree as ET


class ReportParser(Protocol):
    def parse_lyrpt(self, path: str) -> dict[str, Any]: ...
    def build_drc_json(
        self, parsed: dict[str, Any], case_name: str, design_type: str
    ) -> dict[str, Any]: ...
    def apply_dot_to_polygon_lookup(
        self, data: dict[str, Any], layout_script_path: str
    ) -> int: ...
    def dedupe_violations(self, data: dict[str, Any]) -> int: ...
    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str: ...


@dataclass(frozen=True)
class ViolationEntry:
    rule: str
    key: str
    violation_type: str
    bbox: tuple[int, int, int, int] | None
    multiplicity: int


@dataclass(frozen=True)
class OfficialReport:
    status: Literal["OK", "UNVERIFIED", "INVALID"]
    reason: str
    case: str
    rules: tuple[str, ...]
    raw_counts: Mapping[str, int]
    official_counts: Mapping[str, int]
    total: int
    removed_duplicates: int
    fixed_dots: int
    positions: tuple[tuple[str, str, int], ...]
    violations: tuple[ViolationEntry, ...]
    raw_sha256: str
    raw_path: str


def _raw_counts(tree: ET.Element) -> dict[str, int]:
    counts: Counter[str] = Counter()
    items = tree.find("items")
    if items is None:
        return {}
    for item in items.findall("item"):
        category = item.findtext("category") or ""
        rule = category.strip().strip("'")
        values = item.find("values")
        if values is None:
            continue
        counts[rule] += len(values.findall("value"))
    return dict(counts)


def _structure_error(tree: ET.Element, case: str) -> str | None:
    if tree.tag != "report-database":
        return "unexpected raw report root"
    top = tree.findtext("top-cell")
    if top is not None and top.strip() and top.strip() != case:
        return f"top cell mismatch: {top.strip()} != {case}"
    categories = tree.find("categories")
    if categories is None:
        return "missing categories"
    known: set[str] = set()
    for cat in categories.findall("category"):
        name = (cat.findtext("name") or "").strip().strip("'")
        if not name:
            return "invalid category"
        known.add(name)
    if not known:
        return "missing categories"
    items = tree.find("items")
    if items is None:
        return None
    for item in items.findall("item"):
        raw_category = (item.findtext("category") or "").strip()
        if not raw_category:
            return "missing category"
        rule = raw_category.strip("'")
        if rule not in known:
            return f"missing category: {rule}"
        values = item.find("values")
        if values is None:
            return "missing values"
        entries = values.findall("value")
        if not entries:
            return "missing values"
        if any(value.text is None or not value.text.strip() for value in entries):
            return "missing values"
    return None


def _failed(
    case: str, raw_path: Path, raw_sha: str, reason: str,
    status: Literal["UNVERIFIED", "INVALID"] = "UNVERIFIED",
) -> OfficialReport:
    return OfficialReport(
        status, reason, case, (), MappingProxyType({}), MappingProxyType({}),
        0, 0, 0, (), (), raw_sha, str(raw_path),
    )


def normalize_block(
    raw: Path, script: Path, case: str, parser: ReportParser
) -> OfficialReport:
    raw_path = Path(raw)
    script_path = Path(script)
    if not raw_path.is_file():
        return _failed(case, raw_path, "", "missing raw report")
    raw_bytes = raw_path.read_bytes()
    raw_sha = sha256(raw_bytes).hexdigest()
    try:
        tree = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        return _failed(case, raw_path, raw_sha, f"unreadable raw report: {exc}")
    raw_counts = _raw_counts(tree)
    if not script_path.is_file():
        return _failed(case, raw_path, raw_sha, "missing script")
    error = _structure_error(tree, case)
    if error is not None:
        return _failed(case, raw_path, raw_sha, error)

    captured = io.StringIO()
    try:
        with redirect_stderr(captured):
            parsed = parser.parse_lyrpt(str(raw_path))
            official = parser.build_drc_json(parsed, case, "block")
            fixed = parser.apply_dot_to_polygon_lookup(official, str(script_path))
            try:
                removed = parser.dedupe_violations(official)
            except Exception as exc:
                return _failed(
                    case, raw_path, raw_sha, f"position key unavailable: {exc}"
                )
    except Exception as exc:
        return _failed(case, raw_path, raw_sha, f"parser failed: {exc}")
    if captured.getvalue().strip():
        return _failed(
            case,
            raw_path,
            raw_sha,
            "parser warning: " + captured.getvalue().strip()[:200],
        )

    rules = official.get("rules")
    if not isinstance(rules, dict):
        return _failed(case, raw_path, raw_sha, "missing official rules")
    official_counts: dict[str, int] = {}
    positions: list[tuple[str, str, int]] = []
    entries: list[ViolationEntry] = []
    for rule, info in sorted(rules.items()):
        if not isinstance(info, dict):
            return _failed(case, raw_path, raw_sha, "invalid official rule entry")
        violations = info.get("violations")
        if not isinstance(violations, list):
            return _failed(case, raw_path, raw_sha, "missing official violations")
        official_counts[rule] = int(info.get("violation_count", len(violations)))
        grouped: dict[str, list[dict[str, Any]]] = {}
        for violation in violations:
            if not isinstance(violation, dict):
                return _failed(case, raw_path, raw_sha, "invalid official violation")
            try:
                key = parser._violation_dedupe_key(violation)
            except Exception as exc:
                return _failed(
                    case, raw_path, raw_sha, f"position key unavailable: {exc}"
                )
            if not isinstance(key, str) or not key.strip():
                return _failed(case, raw_path, raw_sha, "position key unavailable")
            grouped.setdefault(key, []).append(violation)
        for key, group in sorted(grouped.items()):
            positions.append((rule, key, len(group)))
            first = group[0]
            bbox_raw = first.get("bbox")
            bbox: tuple[int, int, int, int] | None = None
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
                bbox = (int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3]))
            entries.append(
                ViolationEntry(
                    rule,
                    key,
                    str(first.get("type", "")),
                    bbox,
                    len(group),
                )
            )
    total = sum(official_counts.values())
    raw_total = sum(raw_counts.values())
    position_counts: dict[str, int] = {}
    for rule, _, multiplicity in positions:
        position_counts[rule] = position_counts.get(rule, 0) + multiplicity
    if any(
        position_counts.get(rule, 0) != count
        for rule, count in official_counts.items()
    ):
        return _failed(case, raw_path, raw_sha, "position count mismatch")
    declared = official.get("total_violations")
    if declared is not None and int(declared) != total:
        return _failed(case, raw_path, raw_sha, "inconsistent official counts")
    if any(
        raw_counts[rule] > 0 and official_counts.get(rule, 0) == 0
        for rule in raw_counts
    ):
        return _failed(case, raw_path, raw_sha, "missing rule coverage")
    if raw_total - int(removed) != total:
        return _failed(case, raw_path, raw_sha, "count reconciliation failed")
    return OfficialReport(
        "OK",
        "",
        case,
        tuple(sorted(official_counts)),
        MappingProxyType(raw_counts),
        MappingProxyType(official_counts),
        total,
        int(removed),
        int(fixed),
        tuple(positions),
        tuple(entries),
        raw_sha,
        str(raw_path),
    )
