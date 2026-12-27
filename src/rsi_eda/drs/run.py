"""Controlled, single registered VIA pair. Never dispatch tools or formal evaluation."""
import os
import stat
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
from rsi_eda.drs.selection import Branch, Budget, Claim, opening_problem, select_claim
from rsi_eda.drs.settlement import Experiment, fork_controlled, next_binding, settle_experiment
from rsi_eda.drs.validation import Independent, RevisionCheck, check_scope, freeze_cases
from rsi_eda.memory.binding import Binding, bind
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.revision import Revision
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
    artifacts: dict[str, str] = {}
    errors: dict[str, str] = {}
    for path in result.index.parent.rglob("*"):
        try:
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                continue
            # Even a privileged collector must not certify an unreadable file.
            if not mode & 0o444:
                raise PermissionError("no read permissions")
            artifacts[str(path.resolve())] = sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            errors[str(path.absolute())] = f"{type(exc).__name__}: {exc}"
    if errors and not result.pending:
        result = replace(result, pending="artifact verification failed")
    record = dict(controlled=True, formal=False, prefix=prefix.digest, prefix_ref=str(prefix.ref), artifacts=artifacts,
                  artifact_errors=errors, counts=counts, spent=result.spent, remaining=result.remaining,
                  reasons=result.reasons, stalled=result.stalled, pending=result.pending,
                  receipt=result.receipt, validation=_archive(result.check), **details)
    with result.index.open("xb") as out:
        out.write(canonical_bytes(record))
    return result


class _RegistrationError(ValueError):
    """The physical preregistration no longer matches the original submission."""


def _verify_registration(path: Path, original: os.stat_result, expected: bytes) -> None:
    try:
        actual = path.lstat()
        if (not stat.S_ISREG(actual.st_mode) or actual.st_nlink != 1
                or not os.path.samestat(original, actual)
                or actual.st_ctime_ns != original.st_ctime_ns or path.read_bytes() != expected):
            raise _RegistrationError("registration replaced or modified")
    except OSError as exc:
        raise _RegistrationError(f"registration unavailable: {exc}") from exc


def _validate_opening(opening: Binding, trial: Trial, policy: SettlementPolicy) -> None:
    problem = opening_problem(opening, trial.claim, policy, trial.design)
    if problem:
        raise ValueError(problem)


def run_drs(prefix: Prefix, branch: Branch, budget: Budget, trial: Trial,
            output: Path, policy: SettlementPolicy) -> DrsResult:
    selection = select_claim(prefix, branch, budget, policy=policy, design=trial.design)
    # A sole explicitly registered, source-eligible trial still owes a zero-cost
    # invalid row for a bad opening. Never substitute it for a qualified pick.
    if (selection.claim is None and branch.history == ("wide",)
            and branch.candidates == (trial.claim,) and budget.drc >= 4
            and any(reason.startswith("opening ") for _, reason in selection.rejected)):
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
    frozen = freeze_cases(trial.cases)
    registration = output / "registration.json"
    expected = canonical_bytes((plan, trial.baseline, trial.endpoints, _archive(frozen), trial.refs))
    registration_digest = sha256(expected).hexdigest()
    with registration.open("xb") as stream:
        stream.write(expected)
    original = registration.lstat()
    events: list[Event] = []

    def record(event: Event) -> tuple[Marker, ...] | None:
        # replay_report charges the ledger immediately before this call.
        events.append(event)
        return trial.recording(event)

    runtime = Intervention(output / "pair", record, trial.endpoints)

    def stall(balance: int) -> tuple[tuple[str, ...], str]:
        unused = tuple(c for c in branch.candidates if c != selection.claim)
        rest = replace(branch, candidates=unused, history=selection.route)
        try:
            tail = select_claim(prefix, rest, replace(budget, drc=balance),
                                policy=policy, design=trial.design)
        except (ValueError, OSError, LookupError, RuntimeError, TypeError) as exc:
            blocked = f"continuation blocked: {type(exc).__name__}: {exc}"
            return (blocked,), blocked
        return tail.missing, ""

    try:
        _validate_opening(opening, trial, policy)
        arms = derive_arms(plan, trial.baseline)
        admission = admit_pair(plan, arms, runtime, ledger)
        _verify_registration(registration, original, expected)
        if admission.admitted:
            evidence = apply_pair(plan, admission, runtime, ledger)
        else:
            evidence = ArmEvidence(admission.token, (), ledger.spent, ("initial_admission",))
        verdict = judge_pair(plan, admission, evidence)
        _verify_registration(registration, original, expected)
    except (ValueError, OSError, LookupError, RuntimeError, TypeError) as exc:
        balance = budget.drc - ledger.spent
        missing, blocked = stall(balance)
        if isinstance(exc, _RegistrationError):
            blocked = str(exc)
        failure = DrsResult(index, 1, 0, 0, 0, 0, 1, 0, ledger.spent, balance, None, None,
                            (f"execution invalid: {type(exc).__name__}: {exc}",), missing, blocked)
        return _seal(failure, prefix, selection=selection, reserved=plan.reserved,
                     registration_digest=registration_digest, events=events)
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
            except (ValueError, OSError, LookupError, RuntimeError, TypeError) as exc:
                pending = f"settlement blocked: {exc}"
            if receipt is not None:
                try:
                    new = next_binding(receipt, store, policy, experiment)
                    if new is None:
                        pending = f"publication not released: {receipt.status}"
                    else:
                        check = check_scope(opening, new, frozen, experiment, trial.baseline)
                        if not check.passed:
                            pending = "independent validation failed"
                except (ValueError, OSError, LookupError, RuntimeError, TypeError) as exc:
                    pending = f"validation blocked: {exc}"
    remaining = budget.drc - ledger.spent
    stalled: tuple[str, ...] = ()
    if verdict.status == "INVALID":
        stalled, pending = stall(remaining)
    reports = [start.report for start in admission.starts] + [end.report for end in evidence.ends]
    faults = tuple(f"{event.side}:{event.stage}:{report.reason}"
                   for event, report in zip(events, reports, strict=True) if report.reason)
    result = DrsResult(index, 1, int(verdict.status in ("SUPPORTED", "REFUTED")),
                       int(verdict.status == "SUPPORTED"), int(verdict.status == "REFUTED"),
                       int(verdict.status == "INCONCLUSIVE"), int(verdict.status == "INVALID"),
                       int(bool(arms.confounded)), ledger.spent, remaining, receipt, check,
                       verdict.reasons + faults, stalled, pending)
    return _seal(result, prefix, registration_digest=registration_digest, events=events,
                 reports=verdict.reports, g2=verdict.g2, selection=selection,
                 g1=tuple(s.decision for s in admission.starts), verdict=verdict, arms=arms,
                 charges=dict(initial=len(admission.starts), final=len(evidence.ends),
                              retries=admission.retries, reserved=plan.reserved),
                 actions=tuple(e.action for e in evidence.ends),
                 verification=tuple(e.verification for e in evidence.ends),
                 decisions=tuple(e.verdict for e in evidence.ends))
