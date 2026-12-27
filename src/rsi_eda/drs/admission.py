"""G1 over controlled marker recordings and locally round-tripped W16 GDS."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from rsi_eda.drs.derive import ArmScenes, Arm
from rsi_eda.drs.protocol import Ledger, PairPlan
from rsi_eda.gates.g1 import Admission, Scenario, admit_initial
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile
from rsi_eda.synthetic.pair import Target
from rsi_eda.wide.mechanism import flat_gds
from rsi_eda.wide.signature import Scene
from rsi_eda.wide.mechanism_backend import Bound, Layout, box
from rsi_eda.physical.full_drc import DrcEvidence, Marker


@dataclass(frozen=True)
class Event:
    registration: str
    pair: str
    revision: int
    side: str
    stage: str
    attempt: int
    gds_digest: str


@dataclass(frozen=True)
class Runtime:
    root: Path
    recording: Callable[[Event], tuple[Marker, ...] | None]


@dataclass(frozen=True)
class Start:
    report: DrcEvidence
    decision: Admission


@dataclass(frozen=True)
class PairAdmission:
    scenes: ArmScenes
    revision: int
    starts: tuple[Start, Start]
    history: tuple[Start, ...]
    retries: int
    signatures: tuple[tuple[str, str], ...]

    @property
    def token(self) -> str:
        return canonical_digest((self.scenes, self.revision, self.retries, self.signatures, tuple(
            (s.decision, s.report.verification_id, s.report.gds.sha256, s.report.report_sha256)
            for s in (*self.history, *self.starts))))

    @property
    def admitted(self) -> bool:
        return all(s.decision.status == "ADMITTED" for s in self.starts)


CATALOG = ("SPACE", "VIA")


def replay_report(plan: PairPlan, arm: Arm, runtime: Runtime, ledger: Ledger,
                  revision: int, stage: str, attempt: int) -> DrcEvidence:
    """Only the full-report boundary is recorded. No tool process is launched."""
    if ledger.held < 1 or ledger.held + ledger.spent != plan.reserved:
        raise ValueError("controlled DRC budget exhausted")
    scene = arm.scene
    raw = flat_gds("CONTROLLED", scene)
    digest = sha256(raw).hexdigest()
    event = Event(plan.identity, plan.design.pair_id, revision, arm.side, stage, attempt, digest)
    key = canonical_digest(event)
    folder = runtime.root / key
    folder.mkdir(parents=True)
    layout = Layout("CONTROLLED", scene.dbu_pm / 1_000_000, 1, 0,
                    {f.role: box(f) for f in scene.features})
    gds = Bound(folder / "layout.gds", digest, layout)
    gds.path.write_bytes(raw)
    deck = folder / "controlled.json"
    deck.write_bytes(canonical_bytes((plan.design, CATALOG)))
    probe = ProbeRecord(source="controlled", klayout_path="/controlled/replay", klayout_version="offline",
                        deck_path=str(deck.resolve()), deck_sha256=sha256(deck.read_bytes()).hexdigest(),
                        spacing_rules=frozenset({("SPACE", 1, 0)}))
    env = Preflight(ProcessProfile(observed=probe, approval_source="controlled", permission_source="controlled",
                    klayout_path=probe.klayout_path, klayout_version=probe.klayout_version, top_cell="CONTROLLED",
                    deck_sha256=probe.deck_sha256, layer=1, datatype=0, dbu_nm=Decimal(scene.dbu_pm) / 1000,
                    grid_dbu=1, grid_origin_dbu=(0, 0), spacing_rule="SPACE", scope="full"))
    ledger.held -= 1
    ledger.spent += 1
    failure = ""
    try:
        markers = runtime.recording(event)
    except Exception as exc:
        # The recording boundary has already consumed a check. Seal a failed
        # attempt even if the provider raises instead of returning None.
        failure = f"{type(exc).__name__}: {exc}"
        markers = None
    if gds.path.is_symlink() or not gds.path.is_file() or gds.path.read_bytes() != raw:
        markers = None
    report = folder / "controlled-report.json"
    row: dict[str, object] = dict(controlled=True, event=event, markers=markers)
    if markers is None:
        failure = failure or "missing recording"
        row["failure"] = failure
    data = canonical_bytes(row)
    report.write_bytes(data)
    return DrcEvidence(key, gds, env, None, ("controlled-replay",), report,
                       report_sha256=sha256(data).hexdigest(), categories=CATALOG,
                       markers=markers, reason=failure)


def _start_target(arm: Arm, expected: str) -> Target:
    goal, = arm.scene.goals
    if (any(type(n) is not int or n < 0 for n in
            (goal.min_count, goal.max_count, goal.tolerance_dbu))
            or goal.min_count > goal.max_count
            or goal.expect != "violation" or not goal.min_count
            or goal.interval is None or goal.match_policy != "unique_pair_and_window_v1"
            or goal.completion != "remove_bound_markers" or goal.allowed_incidental):
        raise ValueError("unsupported controlled goal")
    low, high = (0, 0) if expected == "clean" else (goal.min_count, goal.max_count)
    return Target(target_id="space", rule=goal.rule, layer=1, datatype=0,
                    window=goal.window, interval=goal.interval, object_roles=("left", "right"),
                    min_count=low, max_count=high, tolerance_dbu=goal.tolerance_dbu,
                    allowed_incidental=(), expect=expected)


def start_decision(arm: Arm, expected: str, report: DrcEvidence) -> Admission:
    """Recompute the controlled G1 from declarations, report and actual metal edges."""
    decision = admit_initial(Scenario((_start_target(arm, expected),)), report)
    if decision.status != "ADMITTED":
        return decision
    markers = report.markers or ()
    if (any(type(m.multiplicity) is not int or m.multiplicity < 1 for m in markers)
            or sum(m.multiplicity for m in markers) != decision.goals[0].count):
        return replace(decision, status="REJECTED", reason="space: unassigned marker")
    objects = {f.role: box(f) for f in arm.scene.features}
    left, right = objects["left"], objects["right"]
    for marker in markers:
        bounds, span = marker.bounds, marker.projection
        if (bounds.x0 != left.x1 or bounds.x1 != right.x0
                or not max(left.y0, right.y0) <= span.lo < span.hi <= min(left.y1, right.y1)
                or (bounds.y0, bounds.y1) != (span.lo, span.hi)):
            return replace(decision, status="REJECTED", reason="space: inconsistent edges")
    return decision


def _fixed_contract(scene: Scene) -> str:
    """A rebuild can move contours but cannot redefine roles, permissions or goals."""
    fixed = tuple(replace(f, points=()) for f in sorted(scene.features, key=lambda f: f.role))
    return canonical_digest(replace(scene, features=fixed))


def admit_pair(plan: PairPlan, arms: ArmScenes, runtime: Runtime, ledger: Ledger,
               *, previous: PairAdmission | None = None) -> PairAdmission:
    plan.verify()
    revision = 0
    history: list[Start] = []
    retries = 0
    expected_token = plan.identity
    c, t = arms.arms
    signatures = previous.signatures if previous else ()
    current = (c.signature, t.signature)
    if previous is not None:
        if (previous.admitted or previous.scenes.identity != plan.identity
                or previous.scenes.arms[0].family != c.family
                or _fixed_contract(previous.scenes.baseline.scene) != _fixed_contract(arms.baseline.scene)
                or previous.revision >= plan.policy.rebuilds
                or not any(x.decision.status == "REJECTED" for x in previous.starts)
                or current in signatures):
            raise ValueError("unapproved reconstruction")
        expected_token = previous.token
        revision = previous.revision + 1
        retries = previous.retries
        history.extend((*previous.history, *previous.starts))
    if (ledger.registration != expected_token or arms.identity != plan.identity
            or ledger.held < 4 or ledger.held + ledger.spent != plan.reserved
            or (c.side, t.side) != ("C", "T") or c.baseline != t.baseline or c.family != t.family):
        raise ValueError("unbound pair or insufficient reserve")

    arms.verify(plan)
    for arm, expected in zip(arms.arms, plan.design.expected, strict=True):
        if _fixed_contract(arm.scene) != _fixed_contract(arms.baseline.scene):
            raise ValueError("changed baseline goal or fixed contract")
        _start_target(arm, expected)

    def start(arm: Arm, expected: str) -> Start:
        nonlocal retries
        attempt = 0
        while True:
            report = replay_report(plan, arm, runtime, ledger, revision, "initial", attempt)
            result = Start(report, start_decision(arm, expected, report))
            if result.decision.status != "UNVERIFIED" or retries >= plan.policy.retries:
                return result
            history.append(result)
            retries += 1
            attempt += 1

    starts = (start(c, plan.design.expected[0]), start(t, plan.design.expected[1]))
    admission = PairAdmission(arms, revision, starts, tuple(history), retries, (*signatures, current))
    ledger.registration = admission.token
    return admission
