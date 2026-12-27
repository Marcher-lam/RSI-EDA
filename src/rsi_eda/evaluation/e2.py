"""Controlled E2 comparison using the registered RSI-EDA entry point."""
from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict, dataclass, replace

from rsi_eda import SYSTEM_NAME
from rsi_eda.wide.prefix import restore_prefix
from rsi_eda.evaluation.branches import BranchViews
from rsi_eda.evaluation.budgets import Exploration, Resources
from rsi_eda.evaluation.isolation import RunScope, isolate_arm
from rsi_eda.evaluation.manifest import FrozenPlan, Profile, check_locations, checked_path, create_record
from rsi_eda.evaluation.native_rsi_eda import ArmRun, Delivery, RsiEdaDriver, run_rsi_eda
from rsi_eda.evaluation.pair_plan import Arm
from rsi_eda.evaluation.dispatch import Attempt, dispatch_pair
from rsi_eda.evaluation.paired import PairedReport, summarize_pairs
from rsi_eda.evaluation.rows import Evidence, ResultRow, build_row


@dataclass(frozen=True)
class Observation:
    arm: Arm
    profile: Profile
    learning: Exploration


@dataclass(frozen=True)
class Drivers:
    observe: Callable[[RunScope], Observation]
    rsi_eda: Callable[[RunScope], RsiEdaDriver]
    evidence: Callable[[RunScope], Evidence]


@dataclass(frozen=True)
class Account:
    learning: Exploration
    stalled: tuple[str, ...]
    repair_reserved: Resources
    repair_spent: Resources
    repair_unused: Resources | None
    unknown: int


def _accounts(plan: FrozenPlan, views: BranchViews, report: PairedReport) -> tuple[Account, ...]:
    accounts = []
    for arm, share, side in zip(report.arms, plan.plan.allocation.shares,
                                (views.wide, views.drs), strict=True):
        reserved = Resources(*(n * arm.planned for n in share.per_block.quotas()))
        try:
            balance = None if arm.unknown else reserved - arm.known_cost
        except ValueError:
            balance = None
        accounts.append(Account(share.source, side.stalled, reserved, arm.known_cost, balance, arm.unknown))
    return tuple(accounts)


@dataclass(frozen=True)
class GroupReport:
    plan: FrozenPlan
    release: str
    rows: tuple[ResultRow, ...]
    paired: PairedReport | None
    accounts: tuple[Account, ...]
    error: str = ""
    observations: tuple[tuple[str, str, str], ...] = ()

    @property
    def mode(self) -> str:
        return self.plan.plan.allocation.mode

    @property
    def archive(self) -> Path:
        return self.plan.registry.archive / self.plan.ref.key / "results" / "e2"

    @property
    def pin(self) -> Path:
        return self.plan.registry.pins / (self.plan.ref.key + ".e2")

    @property
    def paid(self) -> Resources:
        total = Resources()
        for row in self.rows:
            if row.cost:
                total += row.cost
        return total

    def payload(self) -> bytes:
        summary = self.paired
        pairs = [] if not summary else [
            dict(pair=asdict(p.pair), values=p.values, difference=p.difference, missing=p.missing)
            for p in summary.pairs]
        return json.dumps(dict(
            system=SYSTEM_NAME, experiment="E2", controlled=True, formal=False,
            manifest=asdict(self.plan.ref), release=self.release, mode=self.mode,
            allocation=asdict(self.plan.plan.allocation), accounts=[asdict(a) for a in self.accounts],
            error=self.error, observations=self.observations, rows=[json.loads(r.payload()) for r in self.rows], paid=asdict(self.paid),
            pairs=pairs, arms=[asdict(a) for a in summary.arms] if summary else [],
            blocks=[asdict(b) for b in summary.blocks] if summary else [],
            effective=summary.effective if summary else 0,
            difference=summary.mean_difference if summary else None),
            allow_nan=False, sort_keys=True).encode()

    def verify(self, views: BranchViews) -> None:
        self.plan.audit()
        views.verify()
        data = checked_path(self.archive).read_bytes()
        if (self.error or self.release != sha256(views.record()).hexdigest()
                or checked_path(self.pin).read_bytes() != sha256(data).hexdigest().encode()
                or data != self.payload()):
            raise ValueError("missing or changed E2 group")
        _inventory(self, views)
        current = summarize_pairs(self.plan, self.rows)
        if current != self.paired or self.accounts != _accounts(self.plan, views, current):
            raise ValueError("inconsistent group summary")


@dataclass(frozen=True)
class ExperimentReport:
    prefix: str
    groups: tuple[GroupReport, GroupReport]
    controlled: bool = True
    formal: bool = False

    def verify(self, views: BranchViews) -> None:
        if (self.prefix != views.wide.bill.prefix or self.controlled is not True or self.formal is not False
                or tuple(g.mode for g in self.groups) != ("equal_repair", "equal_total")):
            raise ValueError("wrong experiment registration")
        _layout((self.groups[0].plan, self.groups[1].plan), views)
        for group in self.groups:
            group.verify(views)


def _digest(observation: Observation) -> str:
    return sha256(json.dumps(asdict(observation), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _inventory(group: GroupReport, views: BranchViews) -> None:
    plan = group.plan
    sessions = {r.attempt.scope.session for r in group.rows}
    if len(sessions) != len(group.rows):
        raise ValueError("duplicate session")
    for kind in ("sessions", "attempts"):
        for root in (plan.registry.archive / plan.ref.key / kind,
                     plan.registry.pins / (plan.ref.key + "." + kind)):
            if {p.name for p in checked_path(root).iterdir()} != sessions:
                raise ValueError("incomplete attempt inventory")
    if any(key not in sessions or stage not in ("before", "after", "evidence_error")
           for key, stage, _ in group.observations):
        raise ValueError("unregistered observation")
    for row in group.rows:
        row.attempt.verify()
        scope = row.attempt.scope
        side = (views.wide, views.drs)[scope.index]
        expected = _digest(Observation(scope.arm, plan.profile, side.bill))
        live = [(stage, value) for key, stage, value in group.observations if key == scope.session]
        if row.validity == "valid":
            record = scope.output / row.block / "repair/repair-record.json"
            assignment = json.loads(checked_path(record).read_bytes())["binding"]["assignment"]
            if assignment["targets"] or (row.task_result == "no_repair") != (row.initial_count == 0):
                raise ValueError("wrong whole-block assignment or initial state")
        if row.validity == "valid" and (live != [("before", expected), ("after", expected)]
                or plan.plan.allocation.shares[scope.index].source != side.bill
                or scope.memory != side.memory):
            raise ValueError("valid row missing registered observations")


def _release(views: BranchViews) -> None:
    if checked_path(views.release).read_bytes() != views.record():
        raise ValueError("branch release mismatch")


def _check(scope: RunScope, views: BranchViews, driver: RsiEdaDriver, actual: Observation) -> None:
    scope.verify()
    _release(views)
    side = (views.wide, views.drs)[scope.index]
    arm = scope.arm
    f = scope.frozen
    expected = Observation(arm, f.profile, side.bill)
    # E2 freezes whole blocks. A caller cannot narrow one arm to an
    # unregistered subset, including an absent target that skips repair.
    if driver.guidance.repair.assignment.targets:
        raise ValueError("unregistered target for a whole-block comparison")
    if (type(actual) is not Observation or actual != expected
            or json.dumps(asdict(actual), sort_keys=True) != json.dumps(asdict(expected), sort_keys=True)
            or f.plan.allocation.shares[scope.index].source != side.bill
            or scope.memory != side.memory or scope.memory.kind != "text"
            or arm.system != SYSTEM_NAME or arm.arm != side.bill.arm
            or arm.skills is not False or arm.retrieval != "local3+2"
            or driver.guidance.store.root != side.store or driver.guidance.request != side.request
            or driver.guidance.repair.decisions != "recorded"):
        raise ValueError("unregistered route, policy or learning material")
    side.verify()


def _run(plan: FrozenPlan, views: BranchViews, drivers: Drivers) -> GroupReport:
    rows: list[ResultRow] = []
    observations: list[tuple[str, str, str]] = []
    release = sha256(views.record()).hexdigest()

    def inspect(scope: RunScope, stage: str, driver: RsiEdaDriver) -> None:
        live = drivers.observe(scope)
        observations.append((scope.session, stage, _digest(live)))
        _check(scope, views, driver, live)

    def execute(scope: RunScope) -> ArmRun:
        try:
            driver = drivers.rsi_eda(scope)
            inspect(scope, "before", driver)
        except Exception as exc:
            return ArmRun(scope, "invalid", plan.plan.order.service, Resources(),
                          str(exc) or "configuration unavailable")
        paid = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
        try:
            inspect(scope, "after", driver)
        except Exception as exc:
            return replace(paid, status="invalid", reason=str(exc) or "runtime drift")
        return paid

    try:
        plan.audit()
        views.verify()
        for pair in plan.plan.pairs:
            _release(views)
            runs = dispatch_pair(plan, pair.pair_id, execute)
            for attempt in runs.attempts:
                try:
                    evidence: Evidence | None = drivers.evidence(attempt.scope)
                except Exception as exc:
                    evidence = None
                    observations.append((attempt.scope.session, "evidence_error", str(exc)))
                rows.append(build_row(plan, attempt, evidence))
        paired = summarize_pairs(plan, tuple(rows))
        group = GroupReport(plan, release, tuple(rows), paired, _accounts(plan, views, paired),
                            observations=tuple(observations))
        data = group.payload()
        plan.audit()
        views.verify()
        _inventory(group, views)
        create_record(group.archive, data)
        create_record(group.pin, sha256(data).hexdigest().encode())
        return group
    except Exception as exc:
        # A damaged registry is not authority to write a failure into its archive.
        return GroupReport(plan, release, tuple(rows), None, (), str(exc) or type(exc).__name__,
                           tuple(observations))


def _layout(plans: tuple[FrozenPlan, FrozenPlan], views: BranchViews, *,
            allow_partial: bool = False) -> dict[str, str]:
    if (type(plans) is not tuple or len(plans) != 2 or tuple(p.plan.allocation.mode for p in plans)
            != ("equal_repair", "equal_total") or plans[0].ref.key == plans[1].ref.key):
        raise ValueError("independent budget modes required")
    # A later callback cannot re-admit a group omitted from the joint checks.
    rejected: dict[str, str] = {}
    good: list[FrozenPlan] = []
    for plan in plans:
        try:
            plan.audit()
        except (ValueError, OSError, TypeError, LookupError, AttributeError) as exc:
            if not allow_partial:
                raise ValueError("incomplete E2 registration") from exc
            rejected[plan.ref.key] = str(exc) or type(exc).__name__
            continue
        if plan.profile.primary != "score":
            raise ValueError("unsupported registered primary metric")
        good.append(plan)
    roots = tuple(path for p in good for path in (p.registry.archive, p.registry.pins))
    guard = [views.release.parent, views.drs.registration.parent]
    registration = checked_path(views.wide.registration).read_bytes()
    if sha256(registration).hexdigest() != views.wide.policy_digest:
        raise ValueError("invalid branch registration")
    prefix = checked_path(Path(json.loads(registration)["path"]))
    state = restore_prefix(prefix, views.wide.bill.prefix).state
    guard.extend((prefix.parent, Path(state["memory"])))
    guard.extend(Path(path).parent for path in state["evidence"])
    guard.extend(path for p in good for path in p.registry.protected)
    check_locations(roots, tuple(guard))
    if len(good) == 2:
        a, b = good
        if (a.profile != b.profile or a.plan.split != b.plan.split or a.plan.arms != b.plan.arms
                or a.plan.order != b.plan.order or a.plan.allocation.blocks != b.plan.allocation.blocks
                or tuple(s.source for s in a.plan.allocation.shares)
                != tuple(s.source for s in b.plan.allocation.shares)):
            raise ValueError("budget groups differ outside their allocations")
    return rejected


def run_e2(manifests: tuple[FrozenPlan, FrozenPlan], branch_views: BranchViews,
           drivers: Drivers) -> ExperimentReport:
    rejected = _layout(manifests, branch_views, allow_partial=True)

    def admitted(plan: FrozenPlan) -> GroupReport:
        if error := rejected.get(plan.ref.key):
            return GroupReport(plan, sha256(branch_views.record()).hexdigest(), (), None, (), error)
        return _run(plan, branch_views, drivers)

    repair, total = manifests
    first = admitted(repair)
    second = admitted(total)
    # The second group's callbacks may have invalidated earlier receipts.
    if not first.error:
        try:
            first.verify(branch_views)
        except (ValueError, OSError, TypeError, LookupError, AttributeError) as exc:
            first = replace(first, paired=None, accounts=(), error=str(exc) or type(exc).__name__)
    return ExperimentReport(branch_views.wide.bill.prefix, (first, second))


def _read_attempt(scope: RunScope) -> Attempt:
    plan = scope.frozen
    root = plan.registry.archive / plan.ref.key / "attempts"
    blob = checked_path(root / scope.session).read_bytes()
    pin = checked_path(plan.registry.pins / (plan.ref.key + ".attempts") / scope.session)
    if pin.read_bytes() != sha256(blob).hexdigest().encode():
        raise ValueError("attempt digest changed")
    record = json.loads(blob)
    run = None
    raw = record["raw"]
    if raw is not None:
        delivery = None
        if item := raw["delivery"]:
            delivery = Delivery(**{**item, "score_ref": Path(item["score_ref"])})
        memory = raw["memory"]
        run = ArmRun(scope, raw["status"], raw["service"], Resources(**raw["cost"]),
                     raw["reason"], delivery, tuple(memory) if memory else None,
                     tuple(raw["accepted"]))
    cost = Resources(**record["settled"]) if record["settled"] is not None else None
    attempt = Attempt(scope, run, record["status"], record["reason"], record["retry"],
                      tuple((k, v) for k, v in record["files"]), cost)
    attempt.verify()
    return attempt


def _read_group(plan: FrozenPlan, views: BranchViews,
                evidence: Callable[[RunScope], Evidence]) -> GroupReport:
    plan.audit()
    group = GroupReport(plan, sha256(views.record()).hexdigest(), (), None, ())
    data = checked_path(group.archive).read_bytes()
    if checked_path(group.pin).read_bytes() != sha256(data).hexdigest().encode():
        raise ValueError("group digest changed")
    raw = json.loads(data)
    observed = tuple((k, stage, value) for k, stage, value in raw["observations"])
    missing = {k for k, stage, value in observed if stage == "evidence_error"}
    rows = []
    for row in raw["rows"]:
        scope = isolate_arm(plan, row["pair_id"], SYSTEM_NAME, row["arm"],
                            row["technical_attempt"], resume=True)
        attempt = _read_attempt(scope)
        proof = None if scope.session in missing else evidence(scope)
        rows.append(build_row(plan, attempt, proof))
    paired = summarize_pairs(plan, tuple(rows))
    group = replace(group, rows=tuple(rows), paired=paired, accounts=_accounts(plan, views, paired),
                    observations=observed)
    group.verify(views)
    return group


def read_e2(manifests: tuple[FrozenPlan, FrozenPlan], views: BranchViews,
            evidence: Callable[[RunScope], Evidence]) -> ExperimentReport:
    """Read the two sealed groups without an actor or a repair/score runner."""
    views.verify()
    _layout(manifests, views)
    repair, total = manifests
    first = _read_group(repair, views, evidence)
    second = _read_group(total, views, evidence)
    first.verify(views)
    return ExperimentReport(views.wide.bill.prefix, (first, second))
