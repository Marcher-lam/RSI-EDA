"""Run W00 with a pinned L23 view, a charged D12 start and isolated scoring."""
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path
from time import monotonic

from rsi_eda import SYSTEM_NAME
from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import ApiBudget, Frozen, RecordedDecision, Session, Take, Turn
from rsi_eda.block.assets import AssetSet
from rsi_eda.block.handoff import BindingBundle, seal_handoff
from rsi_eda.block.sanity import SanityCheck
from rsi_eda.block.scoring import ScoreProcess, ScoreRunner, score_handoff
from rsi_eda.block.baseline import (
    FallbackPolicy, InitialEvidence, LaunchBudget, StartRequest, begin_block,
)
from rsi_eda.block.roundtrip import Calibration
from rsi_eda.block.run_files import RunFiles, open_run
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.manifest import RepairLimits, checked_path, check_locations, create_record
from rsi_eda.memory.binding import bind
from rsi_eda.memory.request import canonical_digest
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.runtime.budget import Charge, Event, Ledger, Permit
from rsi_eda.repair.diagnose import Actor, MeteredTools, Opening, RepairBudget
from rsi_eda.repair.guidance import GuidanceBinding, repair_with_guidance
from rsi_eda.repair.initial import InitialReport, MarkerView
from rsi_eda.repair.run import Backend, Delivered, RepairResult
from rsi_eda.tools.expand import Candidate, Condition
from rsi_eda.tools.preview import Parent


def file_digest(path: Path) -> str:
    """Hash the exact registered file. Do not follow substituted paths."""
    if not checked_path(path).is_file():
        raise ValueError("missing registered file")
    return sha256(path.read_bytes()).hexdigest()


def score_path(scope: RunScope) -> Path:
    return scope.output / "score" / "official_score.json"


def _score_pin(scope: RunScope) -> Path:
    frozen = scope.frozen
    return checked_path(frozen.registry.pins / (frozen.ref.key + ".scores") / scope.session)


def _score_receipt(scope: RunScope) -> bytes:
    files = ("score/official_score.json", "score/score_audit.json", "score/score.log",
             "score/result.json", "result.json")
    return json.dumps({name: file_digest(scope.output / name) for name in files},
                      sort_keys=True).encode()


@dataclass(frozen=True)
class Delivery:
    session: str
    gds: str
    report: str
    meta: str
    score: str
    score_ref: Path

    def verify(self, scope: RunScope) -> float:
        """Return the D13 elapsed time only for the D14/D15 delivery of this attempt."""
        scope.verify()
        if self.session != scope.session or self.score_ref != score_path(scope):
            raise ValueError("foreign delivery")
        root = scope.output
        meta = root / "agent_meta.json"
        _verify_files({root / scope.pair.block / "final.gds": self.gds,
                       root / "final.drc.json": self.report, meta: self.meta,
                       self.score_ref: self.score})
        verify_handoff(scope)
        if _score_pin(scope).read_bytes() != _score_receipt(scope):
            raise ValueError("changed score receipt")
        record = json.loads(meta.read_bytes())
        seconds = record.get("agent_runtime_seconds")
        if (record.get("agent_status") != "success" or type(seconds) not in (int, float)
                or not isfinite(seconds) or seconds < 0):
            raise ValueError("invalid RSI-EDA time receipt")
        return float(seconds)


@dataclass(frozen=True)
class ArmRun:
    scope: RunScope
    status: str
    service: str
    cost: Resources
    reason: str = ""
    delivery: Delivery | None = None
    memory: tuple[str, str, str] | None = None
    accepted: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportExport:
    """Independent binding from one physical verification (raw and normalized)."""
    verification: str
    gds: str
    raw: bytes
    official_digest: str
    official: bytes
    binding: BindingBundle | None = None
    sanity: SanityCheck | None = None


@dataclass(frozen=True, kw_only=True)
class VerifiedStart(InitialEvidence):
    """D12 raw result plus the independently normalized report of this start."""
    official_digest: str


@dataclass(frozen=True)
class RsiEdaDriver:
    calibration: Calibration
    check: Callable[[str], VerifiedStart]
    guidance: GuidanceBinding
    actor: Callable[[RunScope], Actor]
    backend: Callable[[RepairBudget], Backend]
    limits: RepairBudget
    official_report: Callable[[RepairResult], ReportExport]
    assets: AssetSet
    score_runner: ScoreRunner
    service: str


def _one_booking(reply: RecordedDecision, events: tuple[Event, ...]) -> bool:
    """R10 returns exactly one API reservation or denial per invocation."""
    states = tuple(e.state for e in events)
    if reply.outcome == "NOT_BOOKED":
        return states == ("denied",)
    if reply.outcome == "NOT_STARTED":
        return states in (("reserved", "cancelled"), ("reserved", "charged", "not_started"))
    if reply.outcome == "ANSWERED":
        return states == ("reserved", "charged", "started", "completed")
    if reply.outcome == "FAILED" and states == ("reserved", "charged", "not_started"):
        return True
    return (reply.outcome in ("FAILED", "TIMED_OUT", "EXPIRED")
            and states == ("reserved", "charged", "started", "failed"))


class _CheckedActor:
    """Check the actual R10 session on both act and submit."""

    def __init__(self, actor: Actor, scope: RunScope) -> None:
        session = getattr(actor, "session", None)
        if (not isinstance(session, Session) or session.history or session.recording
                or session.last_decision is not None):
            raise ValueError("missing or reused RSI-EDA actor session")
        self.actor = actor
        self.scope = scope
        self.session = session
        self.service = session.service
        self.bookings: list[Event] = []
        self.last: RecordedDecision | None = None
        self.history: tuple[Turn, ...] = ()
        self.recording: tuple[Take, ...] = ()
        self.check()

    def check(self, ledger: Ledger | None = None) -> None:
        if ledger is not None and self.bookings != [e for e in ledger.events if e.request.resource == "api"]:
            raise ValueError("unreported RSI-EDA actor cost")
        if (self.session.last_decision is not self.last or self.session.history != self.history
                or self.session.recording != self.recording):
            raise ValueError("RSI-EDA actor history or recording changed")
        actual = self.session.frozen
        profile = self.scope.frozen.profile
        # Recompute from live fields, including any nested parameter values.
        observed = Frozen(route=actual.route, prompt=actual.prompt, parameters=self.session.parameters)
        if (getattr(self.actor, "session", None) is not self.session
                or self.session.service is not self.service or actual.route != profile.route
                or sha256(actual.prompt.encode()).hexdigest() != profile.prompt
                or self.session.parameters != actual.parameters
                or actual.digest != observed.digest or observed.digest != profile.actor_frozen):
            raise ValueError("actual RSI-EDA actor configuration differs from registration")

    def __call__(self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act") -> RecordedDecision:
        self.check()
        self.scope.verify()
        # Reuse R10's redaction and grammar, before control passes to the adapter.
        expected = Session.request_for(self.session, visible_input, phase)
        start = len(budget.ledger.events)
        decision = self.actor(visible_input, budget, phase=phase)
        if (decision is self.last or self.session.last_decision is not decision
                or decision.request != expected):
            raise ValueError("RSI-EDA actor changed the request or returned another receipt")
        self.last = decision
        if decision.outcome == "ANSWERED":
            raw = decision.response
            if raw is None or decision.decision is None:
                raise ValueError("RSI-EDA actor decision differs from response")
            self.history += (Turn(shown=expected.messages[-1].content, response=raw),)
            self.recording += (Take(request=expected.digest, response=raw, usage=decision.usage),)
        elif decision.decision is not None:
            raise ValueError("RSI-EDA actor returned an unanswered decision")
        self.check()
        charge = replace(budget.charge, resource="api", input_digest=expected.digest)
        events = budget.ledger.events[start:]
        if (not events or any(e.request != charge for e in events)
                or decision.event_id != charge.event_id or events[-1].state != decision.state
                or events[-1].elapsed_seconds != decision.seconds
                or not _one_booking(decision, events)):
            raise ValueError("unbound actor cost")
        self.bookings.extend(events)
        if (decision.frozen != self.session.frozen.digest or decision.request.frozen != decision.frozen
                or decision.request.phase != phase):
            raise ValueError("unbound RSI-EDA decision")
        return decision


class _CheckedBackend:
    """R99 reopens the backend. Check every reading it actually receives."""

    def __init__(self, backend: Backend, rules: str) -> None:
        self.backend = backend
        self.rules = rules
        self.initial: Opening | None = None

    def _checked(self, opening: Opening) -> Opening:
        if canonical_digest(opening.rules) != self.rules:
            raise ValueError("actual RSI-EDA rule bundle differs from registration")
        return opening

    def opening(self) -> Opening:
        actual = self._checked(self.backend.opening())
        if self.initial is not None and self.initial != actual:
            raise ValueError("RSI-EDA initial opening changed")
        self.initial = actual
        return actual

    def settles(self, candidate: Candidate) -> frozenset[Condition]:
        return self.backend.settles(candidate)

    def check(self, candidate: Candidate) -> Verification:
        return self.backend.check(candidate)

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        return self._checked(self.backend.read_back(candidate, verification))

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        return self.backend.deliver(parent, report, out)


class _CheckedMetered(_CheckedBackend):
    def __init__(self, backend: Backend, rules: str, metered: MeteredTools) -> None:
        super().__init__(backend, rules)
        self.ledger = metered.ledger
        self.charge = metered.charge
        self.metered = metered

    def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
        start = len(self.ledger.events)
        result = self.metered.check_with_permit(candidate, permit)
        states = [e.state for e in self.ledger.events[start:] if e.request == permit.request]
        if result.issued and states != ["charged", "started", "completed"]:
            raise ValueError("unsettled formal verification")
        return result


def _cost(ledger: Ledger, elapsed: float) -> Resources:
    drc = ledger.balance("drc")
    return Resources(ledger.balance("api").charged, ceil(elapsed), drc.charged,
                     ledger.balance("program").charged, ledger.balance("preview").charged,
                     ledger.balance("measure").charged, ledger.balance("sanity").charged,
                     drc.started, drc.completed)


def _check_view(scope: RunScope, driver: RsiEdaDriver, view_id: str, expected: str) -> None:
    mem, guide = scope.memory, driver.guidance
    actual = driver.limits
    if RepairLimits(actual.program, actual.view, actual.reach_dbu, actual.step_dbu,
                    actual.edits) != scope.frozen.profile.limits:
        raise ValueError("unregistered repair limits")
    request = guide.request
    if (scope.arm.system != SYSTEM_NAME
            or scope.arm.policy not in ("block_progress", "repair_progress")
            or scope.arm.retrieval != "local3+2" or guide.query_limit != 3
            or guide.repair.assignment.strategy != scope.arm.policy
            or request.mode != "evaluation" or request.allow_empty_fallback
            or request.retrieval_strategy != "rank-v1"
            or (view_id, expected) != (mem.view_id, mem.view_digest)
            or (request.view_id, request.view_sha256) != (view_id, expected)):
        raise ValueError("view or policy mismatch")
    bound = bind(request, guide.store, None)
    if (bound.status != "LOADED" or bound.snapshot_id != mem.snapshot
            or bound.commit_id != mem.commit or bound.snapshot_sha256 != mem.source_digest
            or tuple((r.experience_id, r.revision) for r in bound.entries) != mem.revisions):
        raise ValueError("invalid view: " + bound.reason)
    raw = guide.store.read_path(f"views/{view_id}.json")
    doc = json.loads(raw)
    if (sha256(raw).hexdigest() != expected or doc["kind"] != mem.kind
            or doc["visible_sha256"] != mem.visible_digest):
        raise ValueError("view changed")


def _check_assets(scope: RunScope, driver: RsiEdaDriver) -> None:
    scope.verify()
    _check_view(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    inputs = (driver.guidance.store.root, driver.assets.root)
    check_locations((scope.output,), inputs)
    if (driver.assets.case != scope.pair.block or not driver.assets.runnable
            or not callable(driver.score_runner)):
        raise ValueError("unbound scoring driver")
    data, physical = scope.data, scope.frozen.profile.physical
    pins = {"layout_script": data.script, "gds": data.gds, "drc_report": data.report,
            "deck": physical.deck, "process_klayout_reports": physical.parser,
            "sanity_check": physical.sanity, "score_repair": physical.scorer}
    cal = driver.calibration
    deps = cal.dependencies
    if (cal.case != data.block or cal.calibration_id != data.calibration_id
            or cal.status != "QUALIFIED" or cal.differences or cal.original_script_sha256 != data.script
            or cal.rendered_gds_sha256 != data.rendered_gds or cal.original_gds_sha256 != data.gds
            or deps.get("case") != data.block or deps.get("top_cell") != data.top
            or Decimal(deps["dbu_nm"]) * 1000 != physical.dbu_pm
            or deps.get("deck_sha256") != physical.deck
            or deps.get("parser_contract") != "process_klayout_reports"):
        raise ValueError("unbound calibration")
    for key, pin in pins.items():
        asset = driver.assets.entries[key]
        if (asset.name != key or not asset.path.is_relative_to(driver.assets.root)
                or deps.get(key) != pin or asset.sha256 != pin or file_digest(asset.path) != pin):
            raise ValueError("unbound physical asset: " + key)


def run_rsi_eda(scope: RunScope, profile: RsiEdaDriver, view_id: str, expected_digest: str) -> ArmRun:
    ledger = None
    files = None
    try:
        scope.verify()
        f, pair, r = scope.frozen, scope.pair, scope.budget
        if (view_id, expected_digest) != (scope.memory.view_id, scope.memory.view_digest):
            raise ValueError("unexpected view registration")
        _check_assets(scope, profile)
        if profile.service != f.plan.order.service:
            raise ValueError("unexpected RSI-EDA service")
        actor = _CheckedActor(profile.actor(scope), scope)
        _check_assets(scope, profile)
        files = open_run(scope.output, dict(case=pair.block, manifest=f.ref.digest,
                         system=SYSTEM_NAME, arm=scope.arm.arm,
                         session=scope.session, view_id=view_id, view_sha256=expected_digest,
                         seed=pair.seed, repeat=pair.repeat, model=scope.arm.actor,
                         actor_frozen=actor.session.frozen.digest, route=actor.session.frozen.route,
                         service=profile.service, feedback_allowed=False), monotonic)
        ledger = Ledger(scope.session, {"api": r.api, "drc": r.drc, "program": r.attempts,
                        "preview": r.preview, "measure": r.measure, "sanity": r.sanity},
                        seconds=r.seconds, api_timeout=f.profile.timeout or None)
        try:
            return _repair(scope, profile, ledger, files, actor)
        finally:
            ledger.close()
    except Exception as exc:
        # A callback can fail after charging. Preserve this attempt even without a delivery.
        cost = _cost(ledger, files.elapsed()) if ledger and files else Resources()
        return ArmRun(scope, "invalid", profile.service, cost, str(exc) or type(exc).__name__)


def _terminal(result: RepairResult) -> str | None:
    if result.outcome != "UNREPAIRED":
        return {"NO_REPAIR": "no_repair", "PARTIAL": "improved",
                "COMPLETED": "improved"}.get(result.outcome)
    if result.reason.startswith("no budget for "):
        return "budget_exhausted"
    if result.trace.rounds:
        last = result.trace.rounds[-1]
        answer = last.submit or last.decision
        if answer.outcome in ("NOT_BOOKED", "NOT_STARTED", "EXPIRED"):
            return "budget_exhausted"
        if answer.outcome != "ANSWERED" or answer.decision is None:
            return "model_failed"
    if result.reason.startswith(("the program did not finish:", "no new evidence: the program",
                                 "no new evidence: the same refused answer")):
        return "program_failed"
    return "unchanged"


def _positions(markers: tuple[MarkerFact | MarkerView, ...] | None) -> Counter[tuple[str, str]]:
    if markers is None:
        raise ValueError("missing position evidence")
    counts: Counter[tuple[str, str]] = Counter()
    for marker in markers:
        if (not marker.rule or not marker.key or type(marker.multiplicity) is not int
                or marker.multiplicity < 1):
            raise ValueError("invalid marker evidence")
        counts[marker.rule, marker.key] += marker.multiplicity
    return counts


def _close_repair(ledger: Ledger, result: RepairResult) -> tuple[Event, ...]:
    """Account for D12 and every R99 resource before handing control to exporters."""
    ledger.close()
    events = ledger.events
    if any(e.state in ("denied", "cancelled") and e.reason == "ledger closed" for e in events):
        raise ValueError("repair funding closed before settlement")
    cost = result.cost
    for state, amounts in (("charged", cost.charged), ("completed", cost.completed),
                           ("failed", cost.failed), ("not_started", cost.not_started)):
        expected = Counter(amounts)
        if state in ("charged", "completed"):
            expected["drc"] += 1  # D12 is charged before the R99 recording starts.
        if Counter(e.request.resource for e in events if e.state == state) != expected:
            raise ValueError("unreported charge outside the repair record")
    for resource in {e.request.resource for e in events}:
        balance = ledger.balance(resource)
        ended = balance.completed + balance.failed + balance.not_started
        if balance.reserved or balance.charged != ended:
            raise ValueError("unsettled repair charge")
    return events


def _repair(scope: RunScope, profile: RsiEdaDriver, ledger: Ledger, files: RunFiles,
            actor: _CheckedActor) -> ArmRun:
    pair = scope.pair
    registered = {files.frozen_path: file_digest(files.frozen_path)}
    charge = Charge("drc", scope.session, pair.block, 1, scope.technical_attempt,
                    "initial", "baseline", pair.input_digest, pair_id=pair.pair_id,
                    arm=scope.arm.arm)
    policies = tuple(FallbackPolicy(scope.data.fallback, pair.pair_id, a.label)
                     for a in scope.frozen.plan.arms)
    start = StartRequest(pair.block, scope.session, pair.block, 1, scope.technical_attempt,
                         policies[scope.index], scope.data.calibration_id, policies)
    baseline = begin_block(profile.calibration, start, LaunchBudget(ledger, charge, profile.check))
    if baseline.status != "VERIFIED_BASELINE" or not isinstance(baseline.initial, VerifiedStart):
        raise ValueError(baseline.reason or "missing initial report binding")
    initial = baseline.initial
    start_path = create_record(files.case_dir / "initial.json",
                               json.dumps(asdict(initial), sort_keys=True).encode())
    registered[start_path] = file_digest(start_path)
    budget = replace(profile.limits, ledger=ledger, charge=replace(
        charge, resource="api", purpose="repair", event_id="repair"))
    tools = profile.backend(budget)
    rules = scope.frozen.profile.actor_rules
    if isinstance(tools, MeteredTools) and tools.ledger is not ledger:
        raise ValueError("foreign RSI-EDA repair ledger")
    backend = (_CheckedMetered(tools, rules, tools) if isinstance(tools, MeteredTools)
               else _CheckedBackend(tools, rules))
    opening = backend.opening()
    positions = tuple((m.rule, m.key, m.multiplicity) for m in opening.report.markers or ())
    if (baseline.initial is None or opening.report.markers is None
            or sorted(baseline.positions) != sorted(positions)
            or sorted(profile.calibration.positions) != sorted(positions)
            or baseline.gds_sha256 != scope.data.baseline or opening.parent.digest != baseline.gds_sha256
            or opening.report.verification_id != baseline.verification_id
            or opening.report.report_sha256 != baseline.initial.report_sha256):
        raise ValueError("initial verification mismatch")
    repair = replace(profile.guidance.repair, run_id=scope.session,
                     task_id=pair.block, revision=1, attempt_id=scope.technical_attempt)
    work = files.case_dir / "repair"
    _check_assets(scope, profile)
    checked_path(work)
    result = repair_with_guidance(replace(profile.guidance, repair=repair), actor,
                                  backend, budget, work)
    settled = _close_repair(ledger, result)

    def check_account() -> None:
        actor.check(ledger)
        if ledger.events != settled:
            raise ValueError("repair ledger changed after repair")

    check_account()
    if ledger.balance("drc").completed != 1 + result.trace.formal_checks:
        raise ValueError("DRC evidence differs from the attempt ledger")
    status = _terminal(result)
    if not status or file_digest(work / "final.gds") != result.parent_digest:
        raise ValueError("invalid repair delivery")
    audit = json.loads((work / "guidance.json").read_bytes())
    if (audit["repair_sha256"] != file_digest(result.archive)
            or audit["binding"]["view_sha256"] != scope.memory.view_digest):
        raise ValueError("guidance mismatch")
    returned = [(row["query"] or {}).get("suggestions", []) for row in audit["turns"]]
    suggestions = sha256(json.dumps(returned, sort_keys=True).encode()).hexdigest()
    repair_files = {**registered, result.archive: audit["repair_sha256"],
                    work / "guidance.json": file_digest(work / "guidance.json"),
                    work / "final.gds": result.parent_digest}
    export = profile.official_report(result)
    check_account()
    _check_assets(scope, profile)
    _verify_files(repair_files)
    if (export.verification != result.trace.report.verification_id
            or export.gds != result.parent_digest
            or sha256(export.raw).hexdigest() != result.report_sha256
            or sha256(export.official).hexdigest() != export.official_digest):
        raise ValueError("report is not bound to final verification")
    accepted = []
    history = []
    parent = scope.data.baseline
    facts = _positions(opening.report.markers)
    sanity = [e.request for e in ledger.events if e.state == "completed"
              and e.request.resource == "sanity" and e.request.run_id == scope.session
              and e.request.task_id == pair.block and e.request.attempt_id == scope.technical_attempt]
    for turn in result.trace.rounds:
        if turn.accepted:
            if turn.parent != parent or not turn.read:
                raise ValueError("broken acceptance history")
            verified = turn.verification
            if (not verified or not verified.issued or verified.hard_status != "PASSED"
                    or verified.parent_digest != parent or verified.deck_sha256 != scope.frozen.profile.physical.deck
                    or verified.candidate_digest != turn.read.parent.digest
                    or verified.verification_id != turn.read.report.verification_id
                    or verified.report_sha256 != turn.read.report.report_sha256):
                raise ValueError("accepted verification and read-back differ")
            after = _positions(turn.read.report.markers)
            if (_positions(verified.parent_facts) != facts
                    or _positions(verified.candidate_facts) != after):
                raise ValueError("G2 facts do not match the actual reports")
            facts = after
            history.append(dict(parent=parent, gds=verified.candidate_digest,
                                verification=verified.verification_id, report=verified.report_sha256,
                                positions=sorted((r, k, n) for (r, k), n in after.items())))
            paid = next((c for c in sanity if c.input_digest == turn.read.parent.digest), None)
            if paid is None:
                raise ValueError("unpaid accepted sanity check")
            sanity.remove(paid)
            if turn.read.parent.digest == result.parent_digest and (
                    export.binding is None or export.binding.parent_digest != parent):
                raise ValueError("incorrect final parent")
            parent = turn.read.parent.digest
            accepted.append((turn.submit or turn.decision).event_id)
    if (parent != result.parent_digest or len(accepted) != result.trace.accepted
            or facts != _positions(result.trace.report.markers)):
        raise ValueError("unverified repair lineage")
    if not accepted and (export.verification != initial.verification_id
                         or export.official_digest != initial.official_digest):
        raise ValueError("changed initial official report")
    trace = create_record(files.case_dir / "accepted.json", json.dumps(history, sort_keys=True).encode())
    repair_files[trace] = file_digest(trace)
    check_account()
    delivery = _seal(scope, files, profile, export, tuple(accepted), repair_files, check_account)
    check_account()
    seconds = delivery.verify(scope)
    return ArmRun(scope, status, profile.service, _cost(ledger, seconds), result.reason, delivery,
                  (scope.memory.source_digest, scope.memory.visible_digest, suggestions), tuple(accepted))


def _verify_files(records: dict[Path, str]) -> None:
    for path, digest in records.items():
        if file_digest(checked_path(path)) != digest:
            raise ValueError("changed RSI-EDA handoff: " + path.name)


def _handoff_pin(scope: RunScope) -> Path:
    f = scope.frozen
    return checked_path(f.registry.pins / (f.ref.key + ".handoffs") / scope.session)


def verify_handoff(scope: RunScope) -> None:
    """Recheck the pre-score seal, independently of any later collection."""
    scope.verify()
    raw = checked_path(scope.root / "rsi-eda-handoff.json").read_bytes()
    if _handoff_pin(scope).read_bytes() != sha256(raw).hexdigest().encode():
        raise ValueError("changed pre-score seal")
    record = json.loads(raw)
    if record["session"] != scope.session:
        raise ValueError("wrong RSI-EDA handoff session")
    _verify_files({Path(path): digest for path, digest in record["files"].items()})


def _check_sanity(scope: RunScope, export: ReportExport, records: dict[Path, str]) -> None:
    binding, check = export.binding, export.sanity
    if (binding is None or not binding.script_path or not binding.raw_report_path
            or not binding.sanity_json_path or not binding.sanity_json_sha256
            or not binding.sanity_log_sha256 or check is None or not check.log_path
            or check.status != "PASSED" or check.exit_code != 0 or check.passed is not True
            or check.connectivity_preserved is not True or type(check.seeds_checked) is not int
            or check.seeds_checked <= 0 or check.json_path != str(binding.sanity_json_path)
            or check.json_sha256 != binding.sanity_json_sha256
            or check.log_sha256 != binding.sanity_log_sha256):
        raise ValueError("missing or failed sanity evidence")
    original = scope.data
    inputs = {"original_gds": original.gds, "original_script": original.script,
              "candidate_gds": binding.gds_sha256, "candidate_script": binding.script_sha256}
    if check.inputs != inputs:
        raise ValueError("sanity checked different inputs")
    for path, expected in (
        (binding.script_path, binding.script_sha256),
        (binding.raw_report_path, binding.raw_report_sha256),
        (binding.sanity_json_path, binding.sanity_json_sha256),
        (Path(check.log_path), binding.sanity_log_sha256),
    ):
        if file_digest(path) != expected or records.setdefault(path, expected) != expected:
            raise ValueError("changed candidate material")
    raw = json.loads(binding.sanity_json_path.read_bytes())
    if (raw.get("passed") is not True or raw.get("connectivity_preserved") is not True
            or type(raw.get("seeds_checked")) is not int or raw["seeds_checked"] != check.seeds_checked):
        raise ValueError("invalid sanity result")


def _seal(scope: RunScope, files: RunFiles, profile: RsiEdaDriver,
          export: ReportExport, accepted: tuple[str, ...], records: dict[Path, str],
          check_account: Callable[[], None]) -> Delivery:
    work = files.case_dir / "repair"
    report = work / "official.json"
    scope.verify()
    create_record(report, export.official)
    records[report] = export.official_digest
    state = files.case_dir / "layout-state.json"
    bindings: dict[str, BindingBundle] = {}
    selection: dict[str, object]
    if accepted:
        binding = export.binding
        if (binding is None or binding.verification_id != export.verification
                or binding.gds_sha256 != export.gds
                or binding.official_report_sha256 != export.official_digest
                or binding.raw_report_sha256 != sha256(export.raw).hexdigest()
                or binding.parser_sha256 != scope.frozen.profile.physical.parser
                or binding.deck_sha256 != scope.frozen.profile.physical.deck):
            raise ValueError("missing accepted binding")
        _check_sanity(scope, export, records)
        bindings[export.verification] = binding
        selection = {"events": [dict(event_id=accepted[-1], decision="ACCEPTED",
                                     verification_id=export.verification,
                                     parent_before=binding.parent_digest,
                                     candidate_digest=export.gds)]}
    else:
        if export.gds != scope.data.baseline:
            raise ValueError("unverified fallback")
        selection = {"baseline": dict(verification_id=export.verification,
                                      gds_path=str(work / "final.gds"), gds_sha256=export.gds,
                                      report_path=str(report), report_sha256=export.official_digest)}
    create_record(state, json.dumps(selection).encode())
    records[state] = file_digest(state)
    if files.elapsed() > scope.budget.seconds:
        raise ValueError("delivery deadline exceeded")
    files.finish()
    if files.elapsed() > scope.budget.seconds:
        raise ValueError("delivery deadline exceeded")
    meta = file_digest(files.agent_meta_path)
    sealed = seal_handoff(files, state, bindings)
    if sealed.status != "SEALED" or not sealed.handoff_path or not sealed.handoff_sha256:
        raise ValueError(sealed.reason or "unsealed handoff")
    scope.verify()
    _check_assets(scope, profile)
    handoff = checked_path(Path(sealed.handoff_path))
    _verify_files(records)
    records[handoff] = sealed.handoff_sha256
    for ref in json.loads(handoff.read_bytes())["references"].values():
        records[Path(ref["path"])] = ref["sha256"]
    for asset in profile.assets.entries.values():
        if asset.sha256 is None:
            raise ValueError("unregistered scoring input")
        records[asset.path] = asset.sha256
    _verify_files(records)
    raw = json.dumps(dict(session=scope.session, files={str(p): v for p, v in records.items()}),
                     sort_keys=True).encode()
    create_record(scope.root / "rsi-eda-handoff.json", raw)
    create_record(_handoff_pin(scope), sha256(raw).hexdigest().encode())
    # D15 writes its log and audit after the external runner returns.
    destination = checked_path(files.root / "score")

    def score(args: tuple[str, ...]) -> ScoreProcess:
        check_account()
        process = profile.score_runner(args)
        check_account()
        _check_assets(scope, profile)
        _verify_files(records)
        for path in (files.result_path, destination / "result.json", destination / "score.log",
                     destination / "score_audit.json"):
            if checked_path(path).exists():
                raise ValueError("scoring output already exists")
        checked_path(score_path(scope))
        return process

    audit = score_handoff(profile.assets, sealed, destination, run=score)
    _verify_files(records)
    verify_handoff(scope)
    if (audit.status != "SCORED" or audit.exit_code != 0 or not audit.official_score_sha256
            or audit.official_score_path != str(score_path(scope))):
        raise ValueError(audit.reason or "missing score audit")
    _check_assets(scope, profile)
    create_record(_score_pin(scope), _score_receipt(scope))
    return Delivery(scope.session, export.gds, export.official_digest, meta,
                    audit.official_score_sha256, score_path(scope))
