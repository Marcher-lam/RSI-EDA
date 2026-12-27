"""Replay one W16 translation on each admitted draft, retaining independent G2s."""
import json
from decimal import Decimal
from hashlib import sha256
from collections.abc import Callable
from dataclasses import dataclass, replace

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.admission import CATALOG, Event, PairAdmission, Runtime, Start, replay_report, start_decision
from rsi_eda.drs.derive import Arm, joint_spacing
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.runtime.binding import ActionRecord, Candidate, EvidenceSet, bind
from rsi_eda.runtime.budget import Charge, Ledger as ToolLedger
from rsi_eda.synthetic.pair import Budget, Grant, Grid
from rsi_eda.wide import mechanism_backend as w16
from rsi_eda.wide.catalog import Domain, Permissions, Provenance, Template, register_template
from rsi_eda.wide.mechanism import Baseline, DevelopmentRule, flat_gds
from rsi_eda.drs.protocol import Ledger, PairPlan
from rsi_eda.gates.g2 import Verdict
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.physical.full_drc import DrcEvidence
from rsi_eda.runtime.binding import Verification
from rsi_eda.wide.mechanism_backend import Action


@dataclass(frozen=True)
class Draft:
    action: Action
    interval: Interval


@dataclass(frozen=True)
class Intervention(Runtime):
    endpoints: tuple[Endpoint, ...]
    execution: Callable[[str, Draft], Draft] | None = None


@dataclass(frozen=True)
class End:
    object_id: str
    action: Action
    report: DrcEvidence
    verification: Verification
    verdict: Verdict
    gap: int
    committed: bool = False


@dataclass(frozen=True)
class ArmEvidence:
    admission: str
    ends: tuple[End, ...]
    spent: int
    mismatches: tuple[str, ...] = ()


def bound_deck(plan: PairPlan, arm: Arm, report: DrcEvidence) -> bool:
    """Require the approved controlled deck at both G1 handoff and judgment."""
    profile = report.env.profile
    probe = report.env.actual
    layout = report.gds.layout
    if (not report.env.runnable or profile.scope != "full"
            or report.command != ("controlled-replay",)
            or profile.approval_source != "controlled" or profile.permission_source != "controlled"
            or probe.source != "controlled" or probe.klayout_path != "/controlled/replay"
            or probe.klayout_version != "offline" or probe.image_digest is not None
            or profile.top_cell != "CONTROLLED" or profile.top_cell != layout.top_cell
            or (profile.layer, profile.datatype) != (1, 0)
            or (layout.layer, layout.datatype) != (1, 0)
            or profile.grid_dbu != 1 or profile.grid_origin_dbu != (0, 0)
            or profile.dbu_nm != Decimal(arm.scene.dbu_pm) / 1000
            or layout.dbu != arm.scene.dbu_pm / 1_000_000
            or profile.spacing_rule != "SPACE" or probe.spacing_rules != {("SPACE", 1, 0)}):
        return False
    deck = report.report.with_name("controlled.json")
    try:
        return (deck.is_file() and not deck.is_symlink()
                and deck.read_bytes() == canonical_bytes((plan.design, CATALOG))
                and report.env.actual.deck_path == str(deck.resolve())
                and probe.deck_sha256 == canonical_digest((plan.design, CATALOG)))
    except OSError:
        return False


def bound_record(plan: PairPlan, report: DrcEvidence, side: str, revision: int, stage: str) -> bool:
    """Check the recording, including its decoded markers and the actual file bytes."""
    try:
        raw = report.report.read_bytes()
        data = json.loads(raw)
        attempt = data["event"]["attempt"]
        event = Event(plan.identity, plan.design.pair_id, revision, side, stage, attempt, report.gds.sha256)
        return (not report.report.is_symlink() and not report.gds.path.is_symlink()
                and type(attempt) is int and 0 <= attempt <= plan.policy.retries
                and report.markers is not None and report.categories == CATALOG
                and report.verification_id == canonical_digest(event)
                and sha256(raw).hexdigest() == report.report_sha256
                and raw == canonical_bytes(dict(controlled=True, event=event, markers=report.markers))
                and sha256(report.gds.path.read_bytes()).hexdigest() == report.gds.sha256)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def target_policy(initial: DrcEvidence) -> Policy:
    """Policy addresses locations. The report and verification retain each occurrence."""
    locations = dict.fromkeys(Location(m.rule, m.key) for m in initial.markers or ())
    return Policy("target_strict", tuple(locations))


def _draft(plan: PairPlan, arm: Arm, start: Start, runtime: Intervention,
           revision: int, action: Action) -> tuple[w16.Environment, w16.Parent]:
    d = plan.design
    scene = arm.scene
    r = start.report
    if (scene.bounds is None or not scene.max_delta or not scene.max_actions
            or not r.report_sha256 or r.markers is None or r.gds.path.read_bytes() != flat_gds("CONTROLLED", scene)):
        raise ValueError("ineligible W16 parent")
    grant = Grant(owner="CONTROLLED", definition="rect", layer=1, datatype=0,
                  placements=(d.role,), action="translate_x")
    source = Provenance("controlled", arm.family, arm.baseline, "development", "offline")
    limits = Budget(max_actions=scene.max_actions, max_drc=plan.reserved, timeout_s=30)
    grants = Permissions((source,), (grant,), limits)
    grid = Grid(dbu_pm=scene.dbu_pm, step=scene.edit_step, origin_x=0, origin_y=0, rounding="exact")
    spec = Template("via", "v1", "mechanism", "via", "open", tuple(f.role for f in scene.features),
                    (Domain("dx", d.delta, d.delta),), (grant,), grid, limits)
    template = register_template(spec, source, grants)
    charge = Charge("drc", plan.identity, arm.side, revision, 0, r.verification_id,
                    "initial", action.parent, pair_id=d.pair_id, arm=arm.side)
    env = w16.Environment(template, grants, DevelopmentRule("SPACE", 1, 0, d.minimum),
                          ToolLedger("controlled", {"drc": 0}), charge, runtime.root,
                          scene.bounds, scene.max_delta, runtime.endpoints, (("via", ((1, 0),)),))
    opening = Baseline(arm.baseline, d.bundle, "full", r.gds.path, r.gds.sha256, r.report,
                       r.report_sha256, tuple(m.position for m in r.markers), charge, template.digest, 0)
    return env, w16.Parent(scene, opening, target_policy(r))


def apply_pair(plan: PairPlan, admission: PairAdmission, runtime: Intervention,
               ledger: Ledger) -> ArmEvidence:
    plan.verify()
    if (not admission.admitted or ledger.registration != admission.token or ledger.held < 2
            or plan.identity != admission.scenes.identity):
        raise ValueError("unbound or inadmissible starts")
    d = plan.design
    mismatches = []
    drafts = []
    for arm, start in zip(admission.scenes.arms, admission.starts, strict=True):
        parent = start.report.gds.sha256
        action = Action(d.role, "translate_x", d.delta, parent, 1)
        expected = Draft(action, d.interval)
        actual = runtime.execution(arm.side, expected) if runtime.execution else expected
        for key in ("role", "kind", "delta", "parent", "number"):
            value = getattr(actual.action, key)
            wanted = getattr(action, key)
            if type(value) is not type(wanted) or value != wanted:
                mismatches.append(f"{arm.side}:{key}")
        if actual.interval != d.interval:
            mismatches.append(f"{arm.side}:interval")
        drafts.append(actual)
    # A mapping callback can change the other side's files. Recheck both
    # openings after all mappings and before spending either final check.
    for arm, start, expect in zip(admission.scenes.arms, admission.starts, d.expected, strict=True):
        if (not bound_record(plan, start.report, arm.side, admission.revision, "initial")
                or not bound_deck(plan, arm, start.report)
                or start_decision(arm, expect, start.report) != start.decision):
            mismatches.append(f"{arm.side}:initial_binding")
    if mismatches:
        ledger.registration = canonical_digest(("invalid", admission.token))
        return ArmEvidence(admission.token, (), ledger.spent, tuple(mismatches))

    prepared = []
    for arm, start, draft in zip(admission.scenes.arms, admission.starts, drafts, strict=True):
        action = draft.action
        parent = action.parent
        env, original = _draft(plan, arm, start, runtime, admission.revision, action)
        current = w16._move(arm.scene, action, env)
        checks = w16._checks(original, current, env, action)
        prepared.append((arm, start, action, current, checks, original.policy))

    ends = []
    for arm, start, action, current, checks, policy in prepared:
        parent = action.parent
        report = replay_report(plan, replace(arm, scene=current), runtime, ledger,
                               admission.revision, "final", 0)
        body = canonical_bytes(action).decode()
        record = ActionRecord(parent, canonical_digest(action), body)
        verification = bind(Candidate(parent, record.revision, record, report.gds),
                            EvidenceSet(parent, parent, start.report, report, checks, CATALOG))
        verdict = judge(verification, policy)
        spacing = joint_spacing(current, d.interval)
        ends.append(End(f"{parent}/{action.role}", action, report, verification, verdict, spacing))
    ledger.registration = canonical_digest(("finished", admission.token))
    return ArmEvidence(admission.token, tuple(ends), ledger.spent)
