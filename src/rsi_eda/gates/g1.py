"""G1 admission for declared targets, allowed groups, clean sides and incidentals."""

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.gates.target import locate
from rsi_eda.physical.full_drc import DrcEvidence
from rsi_eda.physical.full_drc import Marker as ReportMarker
from rsi_eda.synthetic.pair import Grant, Incidental, Target

Status = Literal["ADMITTED", "REJECTED", "UNVERIFIED"]
_DIGEST = re.compile("[0-9a-f]{64}")
_LocationKey = tuple[str, str]


@dataclass(frozen=True)
class Scenario:
    """Declared task contract used by G1 and the hidden reference check.

    Targets carry their own window, roles, projection interval, count bounds
    and allowed incidental list. ``expect`` is ``violation`` or ``clean``. A
    group collects targets, each with its own distinct locations. Repeated
    markers at one location count only for its owner. The remaining fields are
    the public permissions and authorization facts checked by M14.
    """

    targets: tuple[Target, ...]
    groups: tuple[tuple[str, ...], ...] = ()
    grant: Grant | None = None
    max_dx: int | None = None
    fixed_roles: tuple[str, ...] = ()
    bounds: Rect | None = None
    solvability: str = "open"


@dataclass(frozen=True)
class GoalResult:
    """Observed result for one declared target."""

    target_id: str
    expect: str
    marker_keys: tuple[str, ...]
    count: int
    reason: str = ""


@dataclass(frozen=True)
class IncidentalObligation:
    """Allowed extra markers with their retain-or-clear obligation."""

    rule: str
    region: Rect
    count: int
    keys: tuple[str, ...]
    must_clear: bool


@dataclass(frozen=True)
class Admission:
    """G1 outcome, bound to the complete report it was computed from."""

    status: Status
    reason: str
    verification_id: str | None = None
    report_sha256: str | None = None
    gds_sha256: str | None = None
    goals: tuple[GoalResult, ...] = ()
    incidental: tuple[IncidentalObligation, ...] = ()


def _target_marker(marker: ReportMarker) -> TargetMarker:
    return TargetMarker(
        key=marker.key,
        rule=marker.rule,
        layer=marker.layer,
        datatype=marker.datatype,
        role_pairs=marker.role_pairs,
        bounds=marker.bounds,
        projection=marker.projection,
        multiplicity=marker.multiplicity,
    )


def _in_window(target: Target, bounds: Rect) -> bool:
    window = target.window
    tolerance = target.tolerance_dbu
    return (
        window.x0 - tolerance <= bounds.x0
        and bounds.x1 <= window.x1 + tolerance
        and window.y0 - tolerance <= bounds.y0
        and bounds.y1 <= window.y1 + tolerance
    )


def _same_site(target: Target, marker: TargetMarker) -> bool:
    return (
        marker.rule == target.rule
        and marker.layer == target.layer
        and marker.datatype == target.datatype
        and _in_window(target, marker.bounds)
    )


def _inside(region: Rect, bounds: Rect) -> bool:
    return (
        region.x0 <= bounds.x0
        and bounds.x1 <= region.x1
        and region.y0 <= bounds.y0
        and bounds.y1 <= region.y1
    )


def _whitelist(scenario: Scenario) -> tuple[Incidental, ...]:
    entries: list[Incidental] = []
    for target in scenario.targets:
        for entry in target.allowed_incidental:
            if entry not in entries:
                entries.append(entry)
    return tuple(entries)


def admit_markers(scenario: Scenario, markers: Sequence[TargetMarker]) -> Admission:
    """Evaluate declarations against normalized markers from a complete report."""
    if not scenario.targets:
        return Admission("REJECTED", "no targets")
    ids = [target.target_id for target in scenario.targets]
    if any(not isinstance(name, str) or not name.strip() for name in ids) or len(
        set(ids)
    ) != len(ids):
        return Admission("REJECTED", "invalid target declaration")
    for target in scenario.targets:
        if target.expect not in ("violation", "clean"):
            return Admission("REJECTED", f"{target.target_id}: invalid expectation")
        if (
            type(target.min_count) is not int
            or type(target.max_count) is not int
            or target.min_count < 0
            or (target.expect == "clean" and target.min_count != 0)
            or target.max_count < target.min_count
            or type(target.tolerance_dbu) is not int
            or target.tolerance_dbu < 0
        ):
            return Admission("REJECTED", f"{target.target_id}: invalid count bounds")
    for group in scenario.groups:
        if (
            not isinstance(group, tuple)
            or not group
            or any(not isinstance(name, str) or name not in ids for name in group)
        ):
            return Admission("REJECTED", "invalid_group")
    for entry in _whitelist(scenario):
        if (
            type(entry.min_count) is not int
            or type(entry.max_count) is not int
            or entry.min_count < 0
            or entry.max_count < entry.min_count
            or type(entry.must_clear) is not bool
        ):
            return Admission("REJECTED", "invalid incidental declaration")
    for marker in markers:
        if type(marker.multiplicity) is not int or marker.multiplicity < 1:
            return Admission("REJECTED", "invalid_count")

    goals: list[GoalResult] = []
    used: set[_LocationKey] = set()
    for target in scenario.targets:
        if target.expect == "clean":
            present = [
                marker for marker in markers if _same_site(target, marker)
            ]
            if present:
                goals.append(
                    GoalResult(
                        target.target_id, "clean", (),
                        sum(m.multiplicity for m in present), "unexpected_marker",
                    )
                )
                return Admission(
                    "REJECTED",
                    f"{target.target_id}: unexpected_marker",
                    goals=tuple(goals),
                )
            goals.append(GoalResult(target.target_id, "clean", (), 0))
            continue
        match = locate(target, markers)
        if match.reason is not None:
            goals.append(GoalResult(target.target_id, "violation", (), 0, match.reason))
            return Admission(
                "REJECTED", f"{target.target_id}: {match.reason}", goals=tuple(goals)
            )
        goals.append(
            GoalResult(
                target.target_id, "violation", match.marker_keys, len(match.marker_keys)
            )
        )
        locations = {(target.rule, key) for key in match.marker_keys}
        shared = used.intersection(locations)
        if shared:
            rule, key = min(shared)
            return Admission(
                "REJECTED", f"double_credit: {rule} {key}", goals=tuple(goals)
            )
        used.update(locations)

    for target in scenario.targets:
        if target.expect == "clean":
            continue
        for marker in markers:
            if _same_site(target, marker) and len(marker.role_pairs) != 1:
                return Admission(
                    "REJECTED",
                    f"{target.target_id}: ambiguous_position",
                    goals=tuple(goals),
                )

    extras = [
        marker for marker in markers if (marker.rule, marker.key) not in used
    ]
    entries = _whitelist(scenario)
    counts = [0] * len(entries)
    keys_by_entry: list[list[str]] = [[] for _ in entries]
    for marker in extras:
        matches = [
            index
            for index, entry in enumerate(entries)
            if entry.rule == marker.rule and _inside(entry.region, marker.bounds)
        ]
        if not matches:
            return Admission(
                "REJECTED",
                f"incidental: unlisted marker {marker.rule} {marker.key}",
                goals=tuple(goals),
            )
        if len(matches) > 1:
            return Admission(
                "REJECTED",
                f"ambiguous_incidental: {marker.rule} {marker.key}",
                goals=tuple(goals),
            )
        index = matches[0]
        counts[index] += marker.multiplicity
        keys_by_entry[index].extend([marker.key] * marker.multiplicity)
    obligations: list[IncidentalObligation] = []
    for index, entry in enumerate(entries):
        if not entry.min_count <= counts[index] <= entry.max_count:
            return Admission(
                "REJECTED",
                f"incidental_out_of_whitelist: {entry.rule} count "
                f"{counts[index]} outside [{entry.min_count}, {entry.max_count}]",
                goals=tuple(goals),
            )
        obligations.append(
            IncidentalObligation(
                rule=entry.rule,
                region=entry.region,
                count=counts[index],
                keys=tuple(keys_by_entry[index]),
                must_clear=entry.must_clear,
            )
        )
    return Admission(
        "ADMITTED", "", goals=tuple(goals), incidental=tuple(obligations)
    )


def _placement_matches(initial: DrcEvidence, marker: ReportMarker) -> bool:
    """Check the normalized G1 window against M04's original spacing edges."""
    layout = initial.gds.layout
    if (marker.layer, marker.datatype) != (layout.layer, layout.datatype):
        return False
    dbu = Fraction(str(layout.dbu))
    edges = []
    for edge in marker.position.removeprefix("edge-pair: ").split("/"):
        if not edge.startswith("(") or not edge.endswith(")"):
            return False
        x, y, u, v = (Fraction(n) / dbu for n in re.split("[,;]", edge[1:-1]))
        if x != u or any(n.denominator != 1 for n in (x, y, v)):
            return False
        edges.append((int(x), int(min(y, v)), int(max(y, v))))
    left, right = sorted(edges)
    x0, lo, hi = left
    x1, bottom, top = right
    roles = tuple(
        (a, b) for a, first in layout.objects.items() for b, second in layout.objects.items()
        if a != b and first.x1 == x0 and second.x0 == x1
        and first.y0 <= lo and hi <= first.y1 and second.y0 <= bottom and top <= second.y1
    )
    return (marker.key == repr((left, right)) and marker.role_pairs == roles
            and marker.bounds == Rect(x0, min(lo, bottom), x1, max(hi, top))
            and marker.projection == Interval(max(lo, bottom), min(hi, top)))


def _staged_inputs_match(initial: DrcEvidence) -> bool:
    if initial.request is not None and initial.request.input_digest not in (None, initial.gds.sha256):
        return False
    directory = initial.directory
    inputs = Path("/inputs") if initial.docker else directory
    output = Path("/out/report.lyrdb") if initial.docker else initial.report
    expected = (initial.env.actual.klayout_path, "-b", "-r", str(inputs / "deck.lydrc"),
                "-rd", f"in_gds={inputs / 'input.gds'}", "-rd", f"report_file={output}")
    if initial.command != expected or initial.report.name != "report.lyrdb":
        return False
    try:
        for name, digest in (("input.gds", initial.gds.sha256),
                             ("deck.lydrc", initial.env.actual.deck_sha256)):
            path = directory / name
            if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                return False
    except OSError:
        return False
    return True


def _reported_rows_match(initial: DrcEvidence, raw: bytes) -> bool:
    """A lost marker during handoff must never establish a clean side."""
    markers = initial.markers
    if markers is None:
        return False
    try:
        if initial.command == ("controlled-replay",) or initial.command[:1] == (
            "klayout.db.Region.space_check",
        ):
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("markers"), list):
                return False
            if initial.command == ("controlled-replay",):
                expected = json.dumps([asdict(m) for m in markers], sort_keys=True)
                return json.dumps(data["markers"], sort_keys=True) == expected
            return [m.position for m in markers] == list(data["markers"])
        if initial.directory.name != initial.verification_id or initial.exit_code != 0:
            return False
        root = ET.fromstring(raw)
        rows = root.findall("items/item")
        if (len(root.findall("items")) != 1 or len(rows) != len(markers)
                or rows != root.findall(".//item")):
            return False
        return all(
            row.findtext("multiplicity") == str(marker.multiplicity)
            and row.findtext("values/value") == marker.position
            and len(row.findall(".//value")) == 1
            and row.findtext("category") in (marker.rule, f"'{marker.rule}'")
            and _placement_matches(initial, marker)
            for row, marker in zip(rows, markers, strict=True)
        )
    except (ET.ParseError, ValueError, LookupError, RecursionError, ArithmeticError):
        return False


def admit_initial(case: Scenario, initial: DrcEvidence) -> Admission:
    """Admit a task only from a complete, readable full-image report."""

    def refuse(reason: str) -> Admission:
        return Admission(
            "UNVERIFIED",
            reason,
            verification_id=initial.verification_id,
            report_sha256=initial.report_sha256,
            gds_sha256=initial.gds.sha256,
        )

    if initial.markers is None or initial.status != "VERIFIED":
        return refuse(
            f"missing complete report: {initial.reason or 'incomplete report'}"
        )
    if initial.env.profile.scope != "full":
        return refuse("scope insufficient")
    if not initial.env.runnable:
        return refuse(f"preflight incomplete: {initial.env.gaps}")
    if not isinstance(initial.verification_id, str) or not initial.verification_id.strip():
        return refuse("missing verification id")
    try:
        gds = initial.gds.path
        if (gds.is_symlink() or not gds.is_file()
                or sha256(gds.read_bytes()).hexdigest() != initial.gds.sha256):
            return refuse("missing or changed GDS")
    except OSError:
        return refuse("missing or changed GDS")
    report_sha256 = initial.report_sha256
    if not isinstance(report_sha256, str) or not _DIGEST.fullmatch(report_sha256):
        return refuse("missing complete report: missing report digest")
    try:
        if initial.report.is_symlink() or not initial.report.is_file():
            return refuse("missing complete report: report file")
        raw = initial.report.read_bytes()
    except OSError:
        return refuse("missing complete report: report file")
    if sha256(raw).hexdigest() != report_sha256:
        return refuse("missing complete report: report digest mismatch")
    required_rules = [target.rule for target in case.targets]
    required_rules.extend(entry.rule for entry in _whitelist(case))
    for rule in required_rules:
        if rule not in initial.categories:
            return refuse(f"rule not covered: {rule}")
    for target in case.targets:
        if (target.rule, target.layer, target.datatype) not in initial.env.actual.spacing_rules:
            return refuse(f"missing rule coverage for {target.target_id}")
    if initial.command[:1] not in (("controlled-replay",), ("klayout.db.Region.space_check",)):
        if not _staged_inputs_match(initial):
            return refuse("report command, GDS or deck differs from checked input")
    result = admit_markers(
        case, tuple(_target_marker(marker) for marker in initial.markers)
    )
    # Explicit ambiguity is already a hard G1 rejection. A missing row,
    # however, cannot be interpreted as either a missing target or a clean side.
    ambiguous = result.reason.endswith((": ambiguous_roles", ": ambiguous_position"))
    if not ambiguous and not _reported_rows_match(initial, raw):
        return refuse("inconsistent complete report and marker evidence")
    return replace(
        result,
        verification_id=initial.verification_id,
        report_sha256=initial.report_sha256,
        gds_sha256=initial.gds.sha256,
    )
