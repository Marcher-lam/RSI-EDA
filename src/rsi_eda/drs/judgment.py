"""Judge the frozen VIA proposition independently from per-side G2."""
import json
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Literal

from rsi_eda.drs.admission import CATALOG, Event, PairAdmission, Start, start_decision
from rsi_eda.drs.derive import Arm, joint_spacing, start_measurements
from rsi_eda.drs.intervention import ArmEvidence, End, bound_deck, bound_record, target_policy
from rsi_eda.gates.g2 import judge
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.physical.full_drc import DrcEvidence
from rsi_eda.runtime.binding import ActionRecord, MarkerFact
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.signature import scene_signature
from rsi_eda.wide.mechanism import flat_gds
from rsi_eda.wide.mechanism_backend import Action, box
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
        if not bound_deck(plan, arm, report):
            return f"{stage}_deck"
    final_event = Event(plan.identity, d.pair_id, admission.revision, arm.side, "final", 0,
                        final.gds.sha256)
    if final.verification_id != canonical_digest(final_event):
        return "final_attempt"
    action = Action(d.role, "translate_x", d.delta, initial.gds.sha256, 1)
    record = ActionRecord(action.parent, canonical_digest(action), canonical_bytes(action).decode())
    if (canonical_bytes(action) != canonical_bytes(end.action)
            or end.object_id != f"{action.parent}/{d.role}" or end.committed):
        return "action"
    shapes = tuple(replace(f, points=tuple((x + d.delta, y) for x, y in f.points))
                   if f.role == d.role else f for f in arm.scene.features)
    expected = replace(arm.scene, features=shapes)
    if (type(end.gap) is not int or end.gap != joint_spacing(expected, d.interval)
            or initial.gds.path.read_bytes() != flat_gds("CONTROLLED", arm.scene)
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
    if (end.verdict.decision in ("INVALID", "UNVERIFIED")
            or judge(v, target_policy(initial)) != end.verdict):
        return "g2"
    if arm.margin < d.delta and not final.markers:
        return "inconsistent_enclosure"
    return ""


def _recorded_arm(plan: PairPlan, current: Arm, report: DrcEvidence, signature: str) -> Arm:
    """Re-bind the frozen role contract to the rectangles from this exact revision."""
    roles = {f.role: f for f in current.scene.features}
    objects = report.gds.layout.objects
    if roles.keys() != objects.keys():
        raise ValueError("changed role set")
    shapes = tuple(replace(roles[name], points=((r.x0, r.y0), (r.x1, r.y0),
                                                (r.x1, r.y1), (r.x0, r.y1)))
                   for name, r in objects.items())
    scene = replace(current.scene, features=shapes)
    grid = GridPolicy(rule_bundle=plan.design.bundle, x_period=1, y_period=1)
    if (flat_gds("CONTROLLED", scene) != report.gds.path.read_bytes()
            or scene_signature(scene, grid, "v1").digest != signature
            or start_measurements(scene, plan.design) != (current.gap, current.margin)):
        raise ValueError("changed initial geometry")
    return replace(current, scene=scene, signature=signature)


def _initial_cost(plan: PairPlan, admission: PairAdmission) -> tuple[int, bool]:
    """Reconcile revisions and attempts against their original, per-side events."""
    groups: dict[tuple[int, str], list[Start]] = {}
    charged: dict[tuple[int, str], int] = {}
    valid = True
    for start in (*admission.history, *admission.starts):
        report = start.report
        raw = report.report.read_bytes()
        event = Event(**json.loads(raw)["event"])
        if (type(event.revision) is not int or not 0 <= event.revision <= admission.revision
                or type(event.attempt) is not int or not 0 <= event.attempt <= plan.policy.retries
                or event.side not in ("C", "T")):
            raise ValueError("invalid attempt")
        key = (event.revision, event.side)
        attempts = groups.setdefault(key, [])
        expected = Event(plan.identity, plan.design.pair_id, event.revision, event.side,
                         "initial", len(attempts), report.gds.sha256)
        body: dict[str, object] = dict(controlled=True, event=event, markers=report.markers)
        if report.markers is None:
            body["failure"] = report.reason
        if (canonical_digest(event) != report.verification_id
                or report.report.is_symlink() or sha256(raw).hexdigest() != report.report_sha256
                or raw != canonical_bytes(body) or report.gds.path.is_symlink()
                or sha256(report.gds.path.read_bytes()).hexdigest() != report.gds.sha256):
            raise ValueError("changed attempt evidence")
        charged[key] = max(charged.get(key, 0), event.attempt + 1)
        if (event != expected or (attempts and (attempts[-1].decision.status != "UNVERIFIED"
                                  or attempts[-1].report.gds.sha256 != report.gds.sha256))):
            valid = False
        attempts.append(start)
    for revision in range(admission.revision + 1):
        rejected = False
        for i, side in enumerate(("C", "T")):
            entries = groups[revision, side]
            last = entries[-1]
            if revision == admission.revision and last != admission.starts[i]:
                valid = False
            for entry in entries:
                arm = _recorded_arm(plan, admission.scenes.arms[i], entry.report,
                                    admission.signatures[revision][i])
                if (not bound_deck(plan, arm, entry.report)
                        or start_decision(arm, plan.design.expected[i], entry.report) != entry.decision):
                    valid = False
            rejected |= last.decision.status == "REJECTED"
        if revision < admission.revision and not rejected:
            valid = False
    return sum(charged.values()), valid


def _fixed_conditions(admission: PairAdmission) -> bool:
    baseline = admission.scenes.baseline.scene
    for arm in admission.scenes.arms:
        shapes = {f.role: f for f in arm.scene.features}
        if set(shapes) != {f.role for f in baseline.features}:
            return False
        normalized = tuple(replace(shapes[f.role], points=f.points) for f in baseline.features)
        if canonical_bytes(replace(arm.scene, features=normalized)) != canonical_bytes(baseline):
            return False
    return True


def judge_pair(plan: PairPlan, admission: PairAdmission, evidence: ArmEvidence) -> PairVerdict:
    g2 = tuple(x.verdict.decision for x in evidence.ends)
    rows: tuple[Start | End, ...] = (*admission.starts, *evidence.ends)
    reports = tuple(x.report.report_sha256 or "" for x in rows)
    errors = list(evidence.mismatches)
    try:
        plan.verify()
    except ValueError:
        errors.append("registration")
    try:
        admission.scenes.verify(plan)
    except (ValueError, KeyError):
        errors.append("derivation")
    admitted = admission.admitted
    if not admitted:
        errors.extend(f"{side}:{s.decision.reason}" for side, s in zip(("C", "T"), admission.starts)
                      if s.decision.status != "ADMITTED")
    signatures = admission.signatures
    current = tuple(arm.signature for arm in admission.scenes.arms)
    expected_ends = 2 if admitted and not evidence.mismatches else 0
    if (plan.identity != admission.scenes.identity or evidence.admission != admission.token
            or len(admission.starts) != 2 or len(evidence.ends) != expected_ends
            or not signatures or signatures[-1] != current or len(set(signatures)) != len(signatures)
            or not 0 <= admission.revision <= plan.policy.rebuilds
            or not 0 <= admission.retries <= plan.policy.retries
            or len(signatures) != admission.revision + 1
            or len(admission.history) != 2 * admission.revision + admission.retries
            or evidence.spent != 2 + expected_ends + len(admission.history)):
        errors.append("pair_binding")
    # Invalid handoffs must not erase the distinct attempts already on disk.
    starts = {s.report.verification_id for s in (*admission.history, *admission.starts)}
    finals = {e.report.verification_id for e in evidence.ends} - starts
    spent = max(evidence.spent, len(starts) + len(finals))
    try:
        cost, consistent = _initial_cost(plan, admission)
        if not consistent or cost + len(finals) != evidence.spent:
            errors.append("initial_history")
            spent = max(spent, cost + len(finals))
        if not _fixed_conditions(admission):
            errors.append("fixed_conditions")
    except (ValueError, OSError, LookupError, TypeError):
        errors.append("initial_history")
    if not errors:
        for arm, start, end in zip(admission.scenes.arms, admission.starts, evidence.ends, strict=True):
            try:
                problem = _problem(plan, admission, arm, start, end)
            except (ValueError, OSError):
                problem = "invalid_evidence"
            if problem:
                errors.append(f"{arm.side}:{problem}")
    if errors:
        return PairVerdict("INVALID", tuple(errors), g2, spent, reports)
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
