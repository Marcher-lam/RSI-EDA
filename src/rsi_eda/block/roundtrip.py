"""D11: calibrate the original image against the unmodified script render."""

import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Literal, Mapping

import klayout.db as db

from rsi_eda.block.assets import AssetSet
from rsi_eda.block.connectivity import Extraction, compare_routes, route_layout
from rsi_eda.block.materialize import (
    BlockDraft,
    Renderer,
    materialize_block,
)
from rsi_eda.block.normalize import OfficialReport, ReportParser, normalize_block
from rsi_eda.block.sanity import SanityRunner, run_sanity, SanityCandidate
from rsi_eda.block.script import parse_script


@dataclass(frozen=True)
class RoundtripDrc:
    status: Literal["VERIFIED", "UNVERIFIED"]
    raw_report: Path | None
    reason: str = ""


@dataclass(frozen=True)
class RoundtripPolicy:
    required_rules: tuple[str, ...]


@dataclass(frozen=True)
class RoundtripProfile:
    case: str
    top_cell: str
    dbu_nm: Decimal
    deck_sha256: str
    parser: ReportParser
    workdir: Path
    drc: Callable[[Path, Path], RoundtripDrc] | None = None
    render: Renderer | None = None
    sanity_runner: SanityRunner | None = None


@dataclass(frozen=True)
class Calibration:
    status: Literal["QUALIFIED", "MISMATCH", "UNSUPPORTED", "UNVERIFIED"]
    reason: str
    calibration_id: str | None
    case: str | None
    original_gds_sha256: str | None
    rendered_gds_sha256: str | None
    original_script_sha256: str | None
    rendered_script_sha256: str | None
    dependencies: Mapping[str, str]
    rule_counts: Mapping[str, int]
    positions: tuple[tuple[str, str, int], ...]
    differences: tuple[str, ...]
    record_path: str | None


@dataclass(frozen=True)
class _Facts:
    top: str
    dbu: float
    cells: tuple[str, ...]
    layers: tuple[tuple[int, int], ...]
    shapes: tuple[tuple[str, int, int, tuple[tuple[int, int], ...]], ...]
    labels: tuple[tuple[str, int, int, str, int, int], ...]
    instances: tuple[tuple[str, str, int, bool, int, int], ...]


def _digest(path: Path) -> str | None:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _canonical(
    vertices: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    if not vertices:
        return vertices
    index = min(range(len(vertices)), key=lambda i: vertices[i])
    forward = vertices[index:] + vertices[:index]
    return min(forward, forward[:1] + tuple(reversed(forward[1:])))


def _facts(path: Path) -> _Facts:
    layout = db.Layout()
    layout.read(str(path))
    tops = [cell.name for cell in layout.top_cells()]
    top = tops[0] if len(tops) == 1 else ",".join(tops)
    cells = tuple(sorted(cell.name for cell in layout.each_cell()))
    indexes = list(layout.layer_indexes())
    layers = tuple(
        sorted(
            {
                (layout.get_info(li).layer, layout.get_info(li).datatype)
                for li in indexes
            }
        )
    )
    shapes: list[tuple[str, int, int, tuple[tuple[int, int], ...]]] = []
    labels: list[tuple[str, int, int, str, int, int]] = []
    instances: list[tuple[str, str, int, bool, int, int]] = []
    for cell in layout.each_cell():
        for li in indexes:
            info = layout.get_info(li)
            for shape in cell.shapes(li).each():
                if shape.is_box():
                    box = shape.box
                    vertices: tuple[tuple[int, int], ...] = (
                        (box.left, box.bottom),
                        (box.left, box.top),
                        (box.right, box.top),
                        (box.right, box.bottom),
                    )
                    shapes.append(
                        (cell.name, info.layer, info.datatype, _canonical(vertices))
                    )
                elif shape.is_polygon():
                    vertices = tuple(
                        (point.x, point.y)
                        for point in shape.polygon.each_point_hull()
                    )
                    shapes.append(
                        (cell.name, info.layer, info.datatype, _canonical(vertices))
                    )
                elif shape.is_path():
                    vertices = tuple(
                        (point.x, point.y)
                        for point in shape.path.polygon().each_point_hull()
                    )
                    shapes.append(
                        (cell.name, info.layer, info.datatype, _canonical(vertices))
                    )
                elif shape.is_text():
                    trans = shape.text.trans
                    labels.append(
                        (
                            cell.name,
                            info.layer,
                            info.datatype,
                            str(shape.text.string),
                            trans.disp.x,
                            trans.disp.y,
                        )
                    )
        for inst in cell.each_inst():
            trans = inst.trans
            instances.append(
                (
                    cell.name,
                    layout.cell(inst.cell_index).name,
                    int(trans.rot),
                    bool(trans.is_mirror()),
                    trans.disp.x,
                    trans.disp.y,
                )
            )
    return _Facts(
        top,
        layout.dbu,
        cells,
        layers,
        tuple(sorted(shapes)),
        tuple(sorted(labels)),
        tuple(sorted(instances)),
    )


def _diff_facts(left: _Facts, right: _Facts) -> tuple[str, ...]:
    diffs: list[str] = []
    if left.top != right.top:
        diffs.append(f"top_cell: {left.top} != {right.top}")
    if left.dbu != right.dbu:
        diffs.append(f"dbu: {left.dbu} != {right.dbu}")
    if left.cells != right.cells:
        diffs.append(f"cells: {left.cells} != {right.cells}")
    if left.layers != right.layers:
        diffs.append(f"layers: {left.layers} != {right.layers}")
    for name, a, b in (
        ("shapes", left.shapes, right.shapes),
        ("labels", left.labels, right.labels),
        ("instances", left.instances, right.instances),
    ):
        if Counter(a) != Counter(b):
            left_only = list((Counter(a) - Counter(b)).items())[:2]
            right_only = list((Counter(b) - Counter(a)).items())[:2]
            diffs.append(
                f"{name} differ: left_only={left_only} right_only={right_only}"
            )
    return tuple(diffs)


def _position_map(
    positions: tuple[tuple[str, str, int], ...],
) -> dict[tuple[str, str], int]:
    counter: Counter[tuple[str, str]] = Counter()
    for rule, key, multiplicity in positions:
        counter[(rule, key)] += multiplicity
    return dict(counter)


def _diff_reports(left: OfficialReport, right: OfficialReport) -> tuple[str, ...]:
    diffs: list[str] = []
    if set(left.rules) != set(right.rules):
        diffs.append(
            f"rules differ: {sorted(left.rules)} != {sorted(right.rules)}"
        )
    if dict(left.official_counts) != dict(right.official_counts):
        diffs.append(
            f"rule counts differ: {dict(left.official_counts)} != "
            f"{dict(right.official_counts)}"
        )
    lp = _position_map(left.positions)
    rp = _position_map(right.positions)
    if lp != rp:
        only_left = [item for item in lp.items() if rp.get(item[0]) != item[1]][:3]
        only_right = [item for item in rp.items() if lp.get(item[0]) != item[1]][:3]
        diffs.append(
            f"positions differ: left_only={only_left} right_only={only_right}"
        )
    return tuple(diffs)


def _golden_report(
    path: Path, parser: ReportParser
) -> tuple[dict[str, int], dict[tuple[str, str], int], tuple[str, ...], str]:
    try:
        data = json.loads(path.read_text())
        rules = data["rules"]
        counts: dict[str, int] = {}
        positions = Counter[tuple[str, str]]()
        for rule, info in rules.items():
            violations = info["violations"]
            count = int(info["violation_count"])
            if count != len(violations):
                return {}, {}, (), f"golden count mismatch for {rule}"
            counts[rule] = count
            for violation in violations:
                key = parser._violation_dedupe_key(violation)
                positions[(rule, key)] += 1
        return counts, dict(positions), tuple(sorted(rules)), ""
    except Exception as exc:
        return {}, {}, (), f"cannot map official report positions: {exc}"


def calibrate_case(
    assets: AssetSet, profile: RoundtripProfile, policy: RoundtripPolicy
) -> Calibration:
    workdir = Path(profile.workdir)
    original_gds = assets.entries["gds"].path
    original_script = assets.entries["layout_script"].path
    original_gds_sha = _digest(original_gds)
    original_script_sha = _digest(original_script)

    def fail(
        status: Literal["MISMATCH", "UNSUPPORTED", "UNVERIFIED"],
        reason: str,
        *,
        differences: tuple[str, ...] = (),
        rendered_sha: str | None = None,
        rendered_script_sha: str | None = None,
    ) -> Calibration:
        return Calibration(
            status,
            reason,
            None,
            None,
            original_gds_sha,
            rendered_sha,
            original_script_sha,
            rendered_script_sha,
            MappingProxyType({}),
            MappingProxyType({}),
            (),
            differences,
            None,
        )

    if not assets.runnable:
        return fail(
            "UNSUPPORTED", "missing assets: " + ", ".join(assets.missing)
        )
    if profile.case != assets.case:
        return fail(
            "MISMATCH", f"case mismatch: {profile.case} != {assets.case}"
        )
    if assets.entries["deck"].sha256 != profile.deck_sha256:
        return fail("MISMATCH", "deck digest mismatch")
    source = original_script.read_text()
    index = parse_script(source)
    if not index.supported or index.top_cell is None or index.dbu is None:
        issues = tuple(
            f"{item.code}@{item.line}: {item.detail}" for item in index.issues
        )
        return fail("UNSUPPORTED", "unsupported layout script", differences=issues)
    if index.top_cell != profile.top_cell:
        return fail(
            "MISMATCH",
            f"top cell mismatch: {index.top_cell} != {profile.top_cell}",
        )
    if Decimal(str(index.dbu)) * 1000 != profile.dbu_nm:
        return fail(
            "MISMATCH", f"dbu mismatch: {index.dbu} vs {profile.dbu_nm}"
        )
    if profile.drc is None or profile.sanity_runner is None:
        return fail("UNVERIFIED", "missing calibration tooling")
    if original_gds_sha is None or original_script_sha is None:
        return fail("UNSUPPORTED", "missing original inputs")

    draft = BlockDraft(parent_digest="calibration", revision="calibration", actions=())
    candidate = materialize_block(
        assets,
        index,
        (),
        draft,
        workdir / "render",
        render=profile.render,
    )
    if (
        candidate.status != "LOCKED"
        or candidate.gds_sha256 is None
        or candidate.script_sha256 is None
        or candidate.gds_path is None
        or candidate.script_path is None
    ):
        return fail(
            "UNVERIFIED" if candidate.status == "REFUSED" else "MISMATCH",
            f"no-mod render failed: {candidate.reason}",
            differences=candidate.differences,
        )
    rendered_gds = Path(candidate.gds_path)
    rendered_script = Path(candidate.script_path)
    rendered_sha = candidate.gds_sha256
    rendered_script_sha = candidate.script_sha256

    try:
        facts_diffs = _diff_facts(_facts(original_gds), _facts(rendered_gds))
    except Exception as exc:
        return fail(
            "MISMATCH",
            f"unreadable layout: {exc}",
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )
    if facts_diffs:
        return fail(
            "MISMATCH",
            "structure mismatch",
            differences=facts_diffs,
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )

    rendered_text = rendered_script.read_text()
    rendered_index = parse_script(rendered_text)
    if not rendered_index.supported:
        return fail(
            "MISMATCH",
            "rendered script unsupported",
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )
    route = compare_routes(
        route_layout(index),
        route_layout(rendered_index),
        Extraction(require_lvs=False, lvs_evidence="calibration"),
    )
    if route.status != "PASSED":
        return fail(
            "MISMATCH",
            "connectivity mismatch",
            differences=(route.reason,),
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )

    drc_original = profile.drc(original_gds, original_script)
    drc_rendered = profile.drc(rendered_gds, rendered_script)
    for name, outcome in (("original", drc_original), ("rendered", drc_rendered)):
        if (
            outcome.status != "VERIFIED"
            or outcome.raw_report is None
            or not Path(outcome.raw_report).is_file()
        ):
            return fail(
                "UNVERIFIED",
                f"{name} drc unverified: {outcome.reason}",
                rendered_sha=rendered_sha,
                rendered_script_sha=rendered_script_sha,
            )
    assert drc_original.raw_report is not None and drc_rendered.raw_report is not None
    original_report = normalize_block(
        Path(drc_original.raw_report), original_script, assets.case, profile.parser
    )
    rendered_report = normalize_block(
        Path(drc_rendered.raw_report), rendered_script, assets.case, profile.parser
    )
    for name, report in (("original", original_report), ("rendered", rendered_report)):
        if report.status != "OK":
            return fail(
                "MISMATCH",
                f"{name} normalization failed: {report.reason}",
                rendered_sha=rendered_sha,
                rendered_script_sha=rendered_script_sha,
            )
    drc_diffs = _diff_reports(original_report, rendered_report)
    if drc_diffs:
        return fail(
            "MISMATCH",
            "formal DRC mismatch",
            differences=drc_diffs,
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )

    golden_counts, golden_positions, golden_rules, golden_error = _golden_report(
        assets.entries["drc_report"].path, profile.parser
    )
    if golden_error:
        return fail(
            "MISMATCH",
            golden_error,
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )
    required = set(policy.required_rules)
    diffs: list[str] = []
    if set(golden_rules) != required:
        diffs.append(
            f"rule universe mismatch: official {sorted(golden_rules)} != "
            f"required {sorted(required)}"
        )
    if set(original_report.rules) != required:
        diffs.append(
            f"rule universe mismatch: normalized {sorted(original_report.rules)} "
            f"!= required {sorted(required)}"
        )
    if dict(original_report.official_counts) != golden_counts:
        diffs.append(
            f"rule counts differ from official report: "
            f"{dict(original_report.official_counts)} != {golden_counts}"
        )
    if _position_map(original_report.positions) != golden_positions:
        diffs.append("position multiset differs from official report")
    if diffs:
        return fail(
            "MISMATCH",
            "official report mismatch",
            differences=tuple(diffs),
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )

    sanity = run_sanity(
        assets,
        SanityCandidate(rendered_script, rendered_gds),
        workdir / "sanity",
        run=profile.sanity_runner,
    )
    if sanity.status != "PASSED":
        return fail(
            "MISMATCH",
            f"no-mod sanity failed: {sanity.reason}",
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )

    dependencies = {
        name: item.sha256
        for name, item in sorted(assets.entries.items())
        if item.sha256 is not None
    }
    dependencies.update(
        {
            "case": assets.case,
            "top_cell": profile.top_cell,
            "dbu_nm": str(profile.dbu_nm),
            "deck_sha256": profile.deck_sha256,
            "parser_contract": "process_klayout_reports",
        }
    )
    rule_counts = dict(rendered_report.official_counts)
    positions = tuple(rendered_report.positions)
    payload: dict[str, object] = {
        "format_version": 1,
        "case": assets.case,
        "top_cell": profile.top_cell,
        "dbu_nm": str(profile.dbu_nm),
        "original_gds_sha256": original_gds_sha,
        "rendered_gds_sha256": rendered_sha,
        "original_script_sha256": original_script_sha,
        "rendered_script_sha256": rendered_script_sha,
        "dependencies": dict(sorted(dependencies.items())),
        "rule_counts": dict(sorted(rule_counts.items())),
        "positions": [[rule, key, mult] for rule, key, mult in positions],
        "sanity_json_sha256": sanity.json_sha256,
        "sanity_log_sha256": sanity.log_sha256,
    }
    calibration_id = sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    payload["calibration_id"] = calibration_id
    workdir.mkdir(parents=True, exist_ok=True)
    record_path = workdir / "calibration.json"
    try:
        with record_path.open("x") as stream:
            stream.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    except FileExistsError:
        return fail(
            "MISMATCH",
            "calibration record already exists",
            rendered_sha=rendered_sha,
            rendered_script_sha=rendered_script_sha,
        )
    return Calibration(
        "QUALIFIED",
        "",
        calibration_id,
        assets.case,
        original_gds_sha,
        rendered_sha,
        original_script_sha,
        rendered_script_sha,
        MappingProxyType(dependencies),
        MappingProxyType(rule_counts),
        positions,
        (),
        str(record_path),
    )
