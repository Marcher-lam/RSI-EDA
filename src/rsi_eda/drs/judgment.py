"""Judge the frozen VIA proposition independently from per-side G2."""
from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.drs.admission import CATALOG, PairAdmission, Start
from rsi_eda.drs.derive import Arm
from rsi_eda.drs.intervention import End, bound_record
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.physical.full_drc import DrcEvidence
from rsi_eda.runtime.binding import ActionRecord, MarkerFact
from rsi_eda.wide.mechanism import flat_gds
from rsi_eda.wide.mechanism_backend import Action, box
from rsi_eda.drs.intervention import ArmEvidence
from rsi_eda.drs.protocol import PairPlan


@dataclass(frozen=True)
class PairVerdict:
    status: Literal["SUPPORTED", "REFUTED", "INCONCLUSIVE", "INVALID"]
    reasons: tuple[str, ...]
    g2: tuple[str, ...]
    spent: int
    reports: tuple[str, ...]
    controlled: Literal[True] = True


def _facts(r: DrcEvidence) -> tuple[MarkerFact, ...]:
    return tuple(MarkerFact(m.rule, m.key, m.multiplicity) for m in r.markers or ())


def _problem(plan: PairPlan, admission: PairAdmission, arm: Arm, start: Start, end: End) -> str:
    d = plan.design
    initial, final = start.report, end.report
    for stage, report in (("initial", initial), ("final", final)):
        if not bound_record(plan, report, arm.side, admission.revision, stage):
            return f"{stage}_report"
        deck = report.report.with_name("controlled.json")
        if (not deck.is_file() or deck.is_symlink() or deck.read_bytes() != canonical_bytes((d, CATALOG))
                or report.env.actual.deck_path != str(deck.resolve())
                or report.env.actual.deck_sha256 != canonical_digest((d, CATALOG))
                or not report.env.runnable or report.env.profile.scope != "full"):
            return f"{stage}_deck"
    action = Action(d.role, "translate_x", d.delta, initial.gds.sha256, 1)
    record = ActionRecord(action.parent, canonical_digest(action), canonical_bytes(action).decode())
    if (action != end.action or end.object_id != f"{action.parent}/{d.role}" or end.committed
            or end.gap != arm.gap + d.delta):
        return "action"
    shapes = tuple(replace(f, points=tuple((x + d.delta, y) for x, y in f.points))
                   if f.role == d.role else f for f in arm.scene.features)
    expected = replace(arm.scene, features=shapes)
    if (initial.gds.path.read_bytes() != flat_gds("CONTROLLED", arm.scene)
            or final.gds.path.read_bytes() != flat_gds("CONTROLLED", expected)):
        return "geometry"
    v = end.verification
    if (not v.issued or v.hard_status == "UNVERIFIED" or not v.hard_items or len(v.hard_items) != 6
            or v.action_sha256 != record.sha256 or v.revision != record.revision
            or v.parent_digest != action.parent or v.parent_gds_sha256 != action.parent
            or v.parent_report_sha256 != initial.report_sha256 or v.report_sha256 != final.report_sha256
            or v.candidate_digest != final.gds.sha256 or v.catalog != CATALOG
            or v.parent_verification_id != initial.verification_id or v.verification_id != final.verification_id
            or v.parent_facts != _facts(initial) or v.candidate_facts != _facts(final)
            or v.deck_sha256 != v.parent_deck_sha256
            or v.deck_sha256 != canonical_digest((d, CATALOG))):
        return "verification"
    names = ("objects", "authorization", "protection", "reachability", "partitions", "no_shorts")
    states = {state for _, state, _ in v.hard_items}
    if (tuple(name for name, _, _ in v.hard_items) != names or states - {"PASSED", "REJECTED"}
            or v.hard_status != ("REJECTED" if "REJECTED" in states else "PASSED")):
        return "hard_checks"
    targets = tuple(Location(m.rule, m.key) for m in initial.markers or ())
    if (end.verdict.decision in ("INVALID", "UNVERIFIED")
            or judge(v, Policy("target_strict", targets)) != end.verdict):
        return "g2"
    if arm.margin < d.delta and not final.markers:
        return "inconsistent_enclosure"
    return ""


def judge_pair(plan: PairPlan, admission: PairAdmission, evidence: ArmEvidence) -> PairVerdict:
    g2 = tuple(x.verdict.decision for x in evidence.ends)
    rows: tuple[Start | End, ...] = (*admission.starts, *evidence.ends)
    reports = tuple(x.report.report_sha256 or "" for x in rows)
    errors = list(evidence.mismatches)
    try:
        plan.verify()
    except ValueError:
        errors.append("registration")
    if not admission.admitted:
        errors.extend(s.decision.reason for s in admission.starts if s.decision.status != "ADMITTED")
    if (plan.identity != admission.scenes.identity or evidence.admission != admission.token
            or len(evidence.ends) != 2 or evidence.spent != 4 + len(admission.history)):
        errors.append("pair_binding")
    if not errors:
        for arm, start, end in zip(admission.scenes.arms, admission.starts, evidence.ends, strict=True):
            problem = _problem(plan, admission, arm, start, end)
            if problem:
                errors.append(f"{arm.side}:{problem}")
    if errors:
        return PairVerdict("INVALID", tuple(errors), g2, evidence.spent, reports)
    d = plan.design
    gaps = admission.scenes.confounded + admission.scenes.missing
    if d.margins[0] - d.margins[1] <= 2 * d.tolerance:
        gaps += ("margin intervals overlap",)
    for arm, end in zip(admission.scenes.arms, evidence.ends):
        if (end.verification.hard_status != "PASSED" or end.gap - d.tolerance < d.minimum
                or not end.verdict.delta or not end.verdict.removed
                or any(m.rule != "VIA" for m in end.report.markers or ())):
            gaps += (f"{arm.side}:spacing or hard checks unresolved",)
        via, = (f for f in arm.scene.features if f.role == "via")
        rect = box(via)
        edge = rect.x0 - arm.margin + d.delta
        for marker in end.report.markers or ():
            if not (marker.rule == "VIA" and marker.role_pairs == (("via", d.role),)
                    and (marker.layer, marker.datatype) == (via.layer, via.datatype)
                    and rect.x0 == marker.bounds.x0 < marker.bounds.x1 == edge
                    and rect.y0 == marker.bounds.y0 == marker.projection.lo >= d.interval.lo
                    and rect.y1 == marker.bounds.y1 == marker.projection.hi <= d.interval.hi):
                gaps += (f"{arm.side}:unrelated location",)
    if gaps:
        return PairVerdict("INCONCLUSIVE", gaps, g2, evidence.spent, reports)
    added = tuple(f"{arm.side}:new_via" for arm, end in zip(admission.scenes.arms, evidence.ends)
                  if end.verdict.delta and any(loc.rule == "VIA" for loc in end.verdict.delta.added))
    if added:
        return PairVerdict("REFUTED", added, g2, evidence.spent, reports)
    return PairVerdict("SUPPORTED", (), g2, evidence.spent, reports)
