"""G1 admission for declared targets, allowed groups, clean sides and incidentals."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Literal

from rsi_eda.core.geometry import Rect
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
    declared group lists target ids that may share marker attribution; every
    other pair of targets must own disjoint markers. The remaining fields are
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


def _shared_group(target_ids: set[str], groups: tuple[tuple[str, ...], ...]) -> bool:
    return any(target_ids <= set(group) for group in groups)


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
    matched: dict[str, set[_LocationKey]] = {}
    for target in scenario.targets:
        if target.expect == "clean":
            present = [
                marker for marker in markers if _same_site(target, marker)
            ]
            if present:
                goals.append(
                    GoalResult(
                        target.target_id, "clean", (), len(present), "unexpected_marker"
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
        matched.setdefault(target.target_id, set()).update(
            (target.rule, key) for key in match.marker_keys
        )

    owners: dict[_LocationKey, list[str]] = {}
    for target_id, locations in matched.items():
        for location in locations:
            if target_id not in owners.setdefault(location, []):
                owners[location].append(target_id)
    for location, target_ids in owners.items():
        if len(target_ids) > 1 and not _shared_group(set(target_ids), scenario.groups):
            return Admission(
                "REJECTED",
                f"double_credit: {location[0]} {location[1]}",
                goals=tuple(goals),
            )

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

    used = {location for locations in matched.values() for location in locations}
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
    result = admit_markers(
        case, tuple(_target_marker(marker) for marker in initial.markers)
    )
    return replace(
        result,
        verification_id=initial.verification_id,
        report_sha256=initial.report_sha256,
        gds_sha256=initial.gds.sha256,
    )
