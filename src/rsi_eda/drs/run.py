"""Controlled, single registered VIA pair. Never dispatch tools or formal evaluation."""
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

from rsi_eda.drs.admission import Event, admit_pair
from rsi_eda.drs.derive import Baseline, derive_arms
from rsi_eda.drs.intervention import ArmEvidence, Intervention, apply_pair
from rsi_eda.drs.judgment import judge_pair
from rsi_eda.drs.protocol import Design, Ledger, Policy, register_pair
from rsi_eda.drs.selection import Branch, Budget, Claim, select_claim
from rsi_eda.drs.settlement import Experiment, fork_controlled, next_binding, settle_experiment
from rsi_eda.drs.validation import Independent, RevisionCheck, check_scope
from rsi_eda.memory.binding import Binding, bind
from rsi_eda.memory.eligibility import admit_learning
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.revision import Match, Observation, Revision
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.physical.full_drc import Marker
from rsi_eda.wide.prefix import Prefix


@dataclass(frozen=True)
class Trial:
    claim: Claim
    design: Design
    baseline: Baseline
    endpoints: tuple[Endpoint, ...]
    recording: Callable[[Event], tuple[Marker, ...] | None]
    cases: tuple[Independent, ...]
    refs: tuple[str, ...] = ()
    revision: Revision | None = None


@dataclass(frozen=True)
class DrsResult:
    index: Path
    planned: int
    valid: int
    supported: int
    refuted: int
    inconclusive: int
    invalid: int
    confounded: int
    spent: int
    remaining: int
    receipt: Settlement | None
    check: RevisionCheck | None
    reasons: tuple[str, ...] = ()
    stalled: tuple[str, ...] = ()
    pending: str = ""
    controlled: Literal[True] = True


def _archive(value: object) -> object:
    # LocalFacts contains immutable sets and read-only mappings.
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _archive(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_archive(v) for v in value]
    if isinstance(value, frozenset):
        return sorted(value)
    return value


def _seal(result: DrsResult, prefix: Prefix, **details: object) -> DrsResult:
    names = ("planned", "valid", "supported", "refuted", "inconclusive", "invalid", "confounded")
    counts = {name: getattr(result, name) for name in names}
    artifacts = {str(p.resolve()): sha256(p.read_bytes()).hexdigest()
                 for p in result.index.parent.rglob("*") if p.is_file() and not p.is_symlink()}
    record = dict(controlled=True, formal=False, prefix=prefix.digest, prefix_ref=str(prefix.ref), artifacts=artifacts,
                  counts=counts, spent=result.spent, remaining=result.remaining,
                  reasons=result.reasons, stalled=result.stalled, pending=result.pending,
                  receipt=result.receipt, validation=_archive(result.check), **details)
    with result.index.open("xb") as out:
        out.write(canonical_bytes(record))
    return result


def _validate_opening(opening: Binding, trial: Trial, policy: SettlementPolicy) -> None:
    claim, design = trial.claim, trial.design
    scope = Match(design.bundle, "spacing", "via", (
        Observation("margin", "gte", design.scope.lo, "dbu"),
        Observation("margin", "lte", design.scope.hi, "dbu"),
    ))
    original = next((r for r in opening.entries if r.experience_id == claim.experience), None)
    if (opening.status != "LOADED" or opening.mode != "repair"
            or not admit_learning(claim.source, "selection", policy.permits).admitted
            or original is None or original.revision != claim.revision or original.status == "retired"
            or original.guidance.claim != claim.proposition or original.match != scope
            or "translate_x" not in original.guidance.procedure):
        raise ValueError("opening permission, revision, action or scope mismatch")


def run_drs(prefix: Prefix, branch: Branch, budget: Budget, trial: Trial,
            output: Path, policy: SettlementPolicy) -> DrsResult:
    selection = select_claim(prefix, branch, budget)
    if prefix.ref.name != "controlled-prefix.json":
        raise ValueError("only a controlled recording may enter this driver")
    if output.resolve().is_relative_to(Path(prefix.state["memory"]).resolve()):
        raise ValueError("output overlaps input")
    index = output / "index.json"
    if selection.status == "STALLED":
        output.mkdir(mode=0o700)
        return _seal(DrsResult(index, 0, 0, 0, 0, 0, 0, 0, 0, budget.drc, None, None,
                               stalled=selection.missing), prefix, selection=selection)
    if selection.claim != trial.claim:
        raise ValueError("unregistered selection")
    ledger = Ledger(budget.drc)
    plan = register_pair(selection, trial.design, Policy(), ledger)
    plan.verify()
    output.mkdir(mode=0o700)
    store = fork_controlled(prefix, output / "memory", policy.registry)
    opening = bind(prefix.binding(policy.registry), store, None)
    (output / "registration.json").write_bytes(canonical_bytes(
        (plan, trial.baseline, trial.endpoints, _archive(trial.cases), trial.refs)))
    runtime = Intervention(output / "pair", trial.recording, trial.endpoints)
    def stall(balance: int) -> tuple[str, ...]:
        unused = tuple(c for c in branch.candidates if c != selection.claim)
        rest = replace(branch, candidates=unused, history=selection.route)
        return select_claim(prefix, rest, replace(budget, drc=balance)).missing

    try:
        _validate_opening(opening, trial, policy)
        arms = derive_arms(plan, trial.baseline)
        admission = admit_pair(plan, arms, runtime, ledger)
        if admission.admitted:
            evidence = apply_pair(plan, admission, runtime, ledger)
        else:
            evidence = ArmEvidence(admission.token, (), ledger.spent, ("initial_admission",))
        verdict = judge_pair(plan, admission, evidence)
    except (ValueError, OSError) as exc:
        balance = budget.drc - ledger.spent
        failure = DrsResult(index, 1, 0, 0, 0, 0, 1, 0, ledger.spent, balance, None, None,
                            (f"execution invalid: {exc}",), stall(balance))
        return _seal(failure, prefix, selection=selection, reserved=plan.reserved)
    experiment = Experiment(plan, admission, evidence, trial.refs)
    receipt = None
    check = None
    pending = ""
    if verdict.status == "REFUTED":
        if trial.revision is None:
            pending = "no approved Learn input"
        else:
            try:
                receipt = settle_experiment(opening, experiment, store, policy, trial.revision)
            except (ValueError, OSError) as exc:
                pending = f"settlement blocked: {exc}"
            if receipt is not None:
                try:
                    new = next_binding(receipt, store, policy, experiment)
                    if new is None:
                        pending = f"publication not released: {receipt.status}"
                    else:
                        check = check_scope(opening, new, trial.cases, experiment, trial.baseline)
                        if not check.passed:
                            pending = "independent validation failed"
                except (ValueError, OSError) as exc:
                    pending = f"validation blocked: {exc}"
    remaining = budget.drc - ledger.spent
    stalled = stall(remaining) if verdict.status == "INVALID" else ()
    result = DrsResult(index, 1, int(verdict.status in ("SUPPORTED", "REFUTED")),
                       int(verdict.status == "SUPPORTED"), int(verdict.status == "REFUTED"),
                       int(verdict.status == "INCONCLUSIVE"), int(verdict.status == "INVALID"),
                       int(bool(arms.confounded)), ledger.spent, remaining, receipt, check,
                       verdict.reasons, stalled, pending)
    return _seal(result, prefix, reports=verdict.reports, g2=verdict.g2, selection=selection,
                 g1=tuple(s.decision for s in admission.starts), verdict=verdict, arms=arms,
                 charges=dict(initial=len(admission.starts), final=len(evidence.ends),
                              retries=admission.retries, reserved=plan.reserved),
                 actions=tuple(e.action for e in evidence.ends),
                 verification=tuple(e.verification for e in evidence.ends),
                 decisions=tuple(e.verdict for e in evidence.ends))
