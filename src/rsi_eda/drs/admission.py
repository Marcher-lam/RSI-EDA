"""G1 over controlled marker recordings and locally round-tripped W16 GDS."""
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from rsi_eda.core.geometry import gap
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.signature import scene_signature
from rsi_eda.drs.derive import ArmScenes, Arm
from rsi_eda.drs.protocol import Ledger, PairPlan
from rsi_eda.gates.g1 import Admission, Scenario, admit_initial
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile
from rsi_eda.synthetic.pair import Target
from rsi_eda.wide.mechanism import flat_gds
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

    @property
    def token(self) -> str:
        return canonical_digest((self.scenes, self.revision, self.retries, tuple(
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
    try:
        markers = runtime.recording(event)
    except (TimeoutError, OSError):
        markers = None
    if gds.path.is_symlink() or not gds.path.is_file() or gds.path.read_bytes() != raw:
        markers = None
    report = folder / "controlled-report.json"
    data = canonical_bytes(dict(controlled=True, event=event, markers=markers))
    report.write_bytes(data)
    return DrcEvidence(key, gds, env, None, ("controlled-replay",), report,
                       report_sha256=sha256(data).hexdigest(), categories=CATALOG,
                       markers=markers, reason="missing recording" if markers is None else "")


def admit_pair(plan: PairPlan, arms: ArmScenes, runtime: Runtime, ledger: Ledger,
               *, previous: PairAdmission | None = None) -> PairAdmission:
    plan.verify()
    revision = 0
    history: list[Start] = []
    retries = 0
    expected_token = plan.identity
    c, t = arms.arms
    if previous is not None:
        if (previous.admitted or previous.scenes.identity != plan.identity
                or previous.scenes.arms[0].family != c.family
                or previous.revision >= plan.policy.rebuilds
                or not any(x.decision.status == "REJECTED" for x in previous.starts)
                or all(flat_gds("CONTROLLED", old.scene) == flat_gds("CONTROLLED", new.scene)
                       for old, new in zip(previous.scenes.arms, arms.arms))):
            raise ValueError("unapproved reconstruction")
        expected_token = previous.token
        revision = previous.revision + 1
        retries = previous.retries
        history.extend((*previous.history, *previous.starts))
    if (ledger.registration != expected_token or arms.identity != plan.identity
            or ledger.held < 4 or ledger.held + ledger.spent != plan.reserved
            or (c.side, t.side) != ("C", "T") or c.baseline != t.baseline or c.family != t.family):
        raise ValueError("unbound pair or insufficient reserve")

    grid = GridPolicy(rule_bundle=plan.design.bundle, x_period=1, y_period=1)
    for item, margin in zip(arms.arms, plan.design.margins):
        objects = {f.role: box(f) for f in item.scene.features}
        if (scene_signature(item.scene, grid, "v1").digest != item.signature
                or item.margin != margin or objects["via"].x0 - objects["right"].x0 != margin
                or item.gap != plan.design.gap or item.scene.goals[0].interval != plan.design.interval
                or gap(objects["left"], objects["right"], plan.design.interval) != item.gap):
            raise ValueError("unbound scene measurements")

    def start(arm: Arm, expected: str) -> Start:
        nonlocal retries
        goal, = arm.scene.goals
        count = int(expected == "violation")
        target = Target(target_id="space", rule="SPACE", layer=1, datatype=0,
                        window=goal.window, interval=plan.design.interval, object_roles=("left", "right"),
                        min_count=count, max_count=count, tolerance_dbu=0, allowed_incidental=(), expect=expected)
        attempt = 0
        while True:
            report = replay_report(plan, arm, runtime, ledger, revision, "initial", attempt)
            result = Start(report, admit_initial(Scenario((target,)), report))
            if result.decision.status != "UNVERIFIED" or retries >= plan.policy.retries:
                return result
            history.append(result)
            retries += 1
            attempt += 1

    starts = (start(c, plan.design.expected[0]), start(t, plan.design.expected[1]))
    admission = PairAdmission(arms, revision, starts, tuple(history), retries)
    ledger.registration = admission.token
    return admission
