"""Dispatch registered RSI-EDA pairs and retain every charged attempt."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import ceil
from pathlib import Path

from rsi_eda import SYSTEM_NAME
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.isolation import RunScope, isolate_arm
from rsi_eda.evaluation.manifest import FrozenPlan, checked_path, create_record
from rsi_eda.evaluation.native_rsi_eda import ArmRun, file_digest
from rsi_eda.evaluation.pair_plan import Pair
from rsi_eda.repair.run import replay

Runner = Callable[[RunScope], ArmRun]
_TERMINALS = ("no_repair", "improved", "unchanged", "model_failed",
              "program_failed", "budget_exhausted")


def _files(scope: RunScope) -> tuple[tuple[str, str], ...]:
    root = checked_path(scope.output)
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError("invalid attempt folder")
    files = []
    for path in sorted(root.rglob("*")):
        if not checked_path(path).is_dir():
            files.append((str(path.relative_to(root)), file_digest(path)))
    return tuple(files)


@dataclass(frozen=True)
class Attempt:
    scope: RunScope
    run: ArmRun | None
    status: str
    reason: str
    retry: bool
    files: tuple[tuple[str, str], ...]

    # Keep the unmodified claim in run, including a misattributed or false receipt.
    cost: Resources | None

    @property
    def archive(self) -> Path:
        f = self.scope.frozen
        return f.registry.archive / f.ref.key / "attempts" / self.scope.session

    @property
    def pin(self) -> Path:
        f = self.scope.frozen
        return f.registry.pins / (f.ref.key + ".attempts") / self.scope.session

    def payload(self) -> bytes:
        s, r = self.scope, self.run
        raw = None if r is None else dict(
            session=r.scope.session, own_scope=r.scope == s,
            service=r.service, status=r.status, reason=r.reason,
            cost=asdict(r.cost), memory=r.memory, accepted=r.accepted,
            delivery=asdict(r.delivery) if r.delivery else None)
        return json.dumps(dict(session=s.session, manifest=s.frozen.ref.digest,
                               system=s.arm.system, arm=s.arm.arm, pair=s.pair.pair_id,
                               number=s.technical_attempt, spent=s.spent.units(),
                               raw=raw, settled=asdict(self.cost) if self.cost else None,
                               status=self.status, reason=self.reason,
                               retry=self.retry, files=self.files),
                          default=str, sort_keys=True, allow_nan=False).encode()

    def verify(self) -> None:
        self.scope.verify()
        blob = checked_path(self.archive).read_bytes()
        if (checked_path(self.pin).read_bytes() != sha256(blob).hexdigest().encode()
                or blob != self.payload() or _files(self.scope) != self.files):
            raise ValueError("attempt record or output changed")
        if self.status == "infrastructure":
            _check_outage(self.scope, self.run)
        if self.status in _TERMINALS:
            if not self.run:
                raise ValueError("missing native run")
            if _verify_delivery(self.scope, self.run) != self.cost or self.cost != self.run.cost:
                raise ValueError("inconsistent charge")


@dataclass(frozen=True)
class PairRuns:
    pair: Pair
    attempts: tuple[Attempt, ...]
    missing: tuple[str, ...]

    def total(self, index: int) -> Resources | None:
        selected = [a for a in self.attempts if a.scope.index == index]
        if not selected or (cost := selected[-1].cost) is None:
            return None
        return selected[-1].scope.spent + cost


def _verify_delivery(scope: RunScope, run: ArmRun) -> Resources:
    if run.scope != scope or run.service != scope.frozen.plan.order.service:
        raise ValueError("wrong scope or service")
    if not run.delivery:
        raise ValueError("missing delivery")
    seconds = ceil(run.delivery.verify(scope))
    settled = _receipt(scope)
    if settled is None or settled.seconds != seconds:
        raise ValueError("missing native charge receipt")
    return settled


def _receipt(scope: RunScope) -> Resources | None:
    """Settle local charges even if other outputs or the returned claim are wrong."""
    f = scope.frozen
    pin = checked_path(f.registry.pins / (f.ref.key + ".handoffs") / scope.session)
    if not pin.exists():
        return None
    data = checked_path(scope.root / "rsi-eda-handoff.json").read_bytes()
    if pin.read_bytes() != sha256(data).hexdigest().encode():
        raise ValueError("unknown receipt")
    receipt = json.loads(data)
    work = scope.output / scope.pair.block / "repair"
    meta = scope.output / "agent_meta.json"
    if receipt["session"] != scope.session:
        raise ValueError("foreign receipt")
    for path in (meta, work / "repair-record.json", work.parent / "initial.json",
                 scope.output / "frozen.json"):
        if receipt["files"][str(path)] != file_digest(path):
            raise ValueError("changed charge evidence")
    seconds = ceil(json.loads(meta.read_bytes())["agent_runtime_seconds"])
    if not replay(work).ok:
        raise ValueError("repair record disagrees")
    trace = json.loads((work / "repair-record.json").read_bytes())
    charged = trace["cost"]["charged"]
    events = trace["events"]
    starts = sum(e["kind"] == "spend" and e["resource"] == "drc" and
                 e["state"] == "started" for e in events)
    # R99 records only the repair bookings. D12 verified the starting image once.
    expected = Resources(charged.get("api", 0), seconds, 1 + charged.get("drc", 0),
                         charged.get("program", 0), charged.get("preview", 0),
                         charged.get("measure", 0), charged.get("sanity", 0),
                         starts + 1, trace["cost"]["completed"].get("drc", 0) + 1)
    expected.check_drc()
    return expected


def _verify_result(scope: RunScope, run: ArmRun) -> None:
    if not run.memory or run.memory[:2] != (scope.memory.source_digest, scope.memory.visible_digest):
        raise ValueError("missing native evidence")
    work = scope.output / scope.pair.block / "repair"
    trace = json.loads((work / "repair-record.json").read_bytes())
    events = trace["events"]
    result = trace["result"]
    guidance = json.loads((work / "guidance.json").read_bytes())
    returned = [(row["query"] or {}).get("suggestions", []) for row in guidance["turns"]]
    if run.memory[2:] != (sha256(json.dumps(returned, sort_keys=True).encode()).hexdigest(),):
        raise ValueError("inconsistent suggestion receipt")
    decisions = [e for e in events if e["kind"] in ("ask", "submit")]
    asks = {e["round"]: e["event_id"] for e in decisions}
    accepted = tuple(asks[e["round"]] for e in events if e["kind"] == "accept")
    last = decisions[-1] if decisions else {}
    if result["outcome"] == "NO_REPAIR":
        status = "no_repair"
    elif accepted:
        status = "improved"
    elif (run.reason.startswith("no budget for ")
          or last.get("outcome") in ("NOT_BOOKED", "NOT_STARTED", "EXPIRED")):
        status = "budget_exhausted"
    elif last and (last["outcome"] != "ANSWERED" or last["decision"] is None):
        status = "model_failed"
    elif run.reason.startswith(("the program did not finish:", "no new evidence: the program",
                                "no new evidence: the same refused answer")):
        status = "program_failed"
    else:
        status = "unchanged"
    if run.accepted != accepted or run.reason != result["reason"] or run.status != status:
        raise ValueError("inconsistent repair result")


def _check_outage(scope: RunScope, run: ArmRun | None) -> None:
    private = {"history", "drafts", "cache"}
    if (not run or not run.reason.strip() or run.delivery or run.memory or run.accepted
            or run.cost.drc_completed or run.cost.attempts or _receipt(scope) is not None
            or any(p.name not in private | {"binding.json"} for p in scope.root.iterdir())
            or any(p.name != ".owner" for directory in private
                   for p in (scope.root / directory).iterdir())):
        raise ValueError("attempt already produced output or lacks outage evidence")


def _settle(scope: RunScope, execute: Runner) -> Attempt:
    run = None
    cost = None
    retry = False
    files: tuple[tuple[str, str], ...] = ()
    status = "invalid"
    try:
        try:
            reply = execute(scope)
            if type(reply) is not ArmRun or type(reply.cost) is not Resources:
                raise ValueError("missing typed charge receipt")
            run = reply
        finally:
            # Inventory the output even if the charge receipt is unreadable.
            try:
                cost = _receipt(scope)
                if cost is None and run and run.scope == scope and not run.delivery:
                    cost = run.cost
            finally:
                files = _files(scope)
        scope.verify()
        if run.scope != scope or run.service != scope.frozen.plan.order.service:
            raise ValueError("wrong scope or service")
        if run.delivery:
            _verify_delivery(scope, run)
        if cost != run.cost:
            raise ValueError("inconsistent cost receipt")
        run.cost.check_drc()
        remaining = scope.budget - run.cost
        reason = run.reason
        if run.status == "infrastructure":
            _check_outage(scope, run)
            status = run.status
            retry = (scope.technical_attempt <= scope.frozen.profile.retries and
                     min(remaining.api, remaining.seconds, remaining.drc, remaining.attempts) > 0)
        elif run.status in _TERMINALS:
            if not run.delivery:
                raise ValueError("missing delivery")
            _verify_result(scope, run)
            status = run.status
        else:
            raise ValueError(reason or "invalid outcome")
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
    attempt = Attempt(scope, run, status, reason, retry, files, cost)
    try:
        scope.frozen.check_registration()
        blob = attempt.payload()
        create_record(attempt.archive, blob)
        create_record(attempt.pin, sha256(blob).hexdigest().encode())
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        return replace(attempt, status="invalid", retry=False, reason=f"unsealed: {exc}")
    return attempt


def _close(pair: Pair, attempts: list[Attempt], missing: dict[int, str]) -> PairRuns:
    # The second runner could have altered an earlier session, including a retry.
    for attempt in attempts:
        try:
            attempt.verify()
        except (ValueError, OSError, LookupError, TypeError, AttributeError) as exc:
            scope = attempt.scope
            missing.setdefault(scope.index, f"{scope.arm.arm}: changed attempt ({exc})")
    return PairRuns(pair, tuple(attempts), tuple(missing[i] for i in pair.order if i in missing))


def dispatch_pair(plan: FrozenPlan, pair_id: str, runners: Runner,
                  retry_policy: int | None = None) -> PairRuns:
    plan.audit()
    pair = next((p for p in plan.plan.pairs if p.pair_id == pair_id), None)
    if (pair is None or any(a.system != SYSTEM_NAME for a in plan.plan.arms)
            or retry_policy is not None and (type(retry_policy) is not int
                                            or retry_policy != plan.profile.retries)):
        raise ValueError("unregistered pair or policy")
    attempts: list[Attempt] = []
    missing: dict[int, str] = {}
    for index in pair.order:
        prior = Resources()
        for number in range(1, plan.profile.retries + 2):
            arm = plan.plan.arms[index]
            try:
                scope = isolate_arm(plan, pair_id, SYSTEM_NAME, arm.arm, number, spent=prior)
            except (OSError, ValueError) as exc:
                if not attempts:
                    raise
                for i in pair.order[pair.order.index(index):]:
                    missing[i] = f"{plan.plan.arms[i].arm}: not launched ({exc})"
                return _close(pair, attempts, missing)
            attempt = _settle(scope, runners)
            attempts.append(attempt)
            if not attempt.retry or attempt.cost is None:
                if attempt.status not in _TERMINALS:
                    missing[index] = f"{arm.arm}: {attempt.reason or attempt.status}"
                break
            prior += attempt.cost
    return _close(pair, attempts, missing)
