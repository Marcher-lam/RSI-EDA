"""Controlled E2 comparison using the registered RSI-EDA entry point."""
from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict, dataclass, replace

from rsi_eda import SYSTEM_NAME
from rsi_eda.drs.selection import Branch, Budget, select_claim
from rsi_eda.drs.validation import _recorded_scene, development_history
from rsi_eda.memory.request import canonical_digest
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.coverage import read_proof
from rsi_eda.wide.partition import Material, Registry, _near
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.wide.run import _check_move
from rsi_eda.wide.signature import Scene, scene_signature
from rsi_eda.evaluation.splits import _source_groups, audit_splits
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
class StartupFailure:
    """A priced infrastructure outage before the native repair entry was started."""
    session: str
    service: str
    cost: Resources
    reason: str


@dataclass(frozen=True)
class Drivers:
    observe: Callable[[RunScope], Observation]
    rsi_eda: Callable[[RunScope], RsiEdaDriver | StartupFailure]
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
        accounts.append(Account(side.bill, side.stalled, reserved, arm.known_cost, balance, arm.unknown))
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
    formal: bool = False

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
            system=SYSTEM_NAME, experiment="E2", controlled=not self.formal,
            formal=self.formal,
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
        if (self.prefix != views.wide.bill.prefix
                or (self.controlled, self.formal) not in ((True, False), (False, True))
                or any(g.formal != self.formal for g in self.groups)
                or tuple(g.mode for g in self.groups) != ("equal_repair", "equal_total")):
            raise ValueError("wrong experiment registration")
        _layout((self.groups[0].plan, self.groups[1].plan), views, formal=self.formal)
        for group in self.groups:
            group.verify(views)


def _digest(observation: Observation) -> str:
    return sha256(json.dumps(asdict(observation), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check_bills(plan: FrozenPlan, views: BranchViews) -> None:
    # Two identically understated manifests must not replace the sealed E11 spend.
    registered = tuple(share.source for share in plan.plan.allocation.shares)
    if registered != (views.wide.bill, views.drs.bill):
        raise ValueError("learning bill differs from verified branch spend")


def _inventory(group: GroupReport, views: BranchViews) -> None:
    plan = group.plan
    _check_bills(plan, views)
    from rsi_eda.evaluation.formal_branches import FormalBranchViews

    if isinstance(views, FormalBranchViews):
        _check_formal_contacts(plan, views)
    else:
        registration = json.loads(read_proof(views.wide.registration, views.wide.policy_digest))
        _check_contacts(plan, views, restore_prefix(checked_path(Path(registration["path"])), views.wide.bill.prefix))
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
        if row.attempt.status == "infrastructure" and live != [("before", expected)]:
            raise ValueError("unregistered startup observation")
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


def _check(scope: RunScope, views: BranchViews, driver: RsiEdaDriver | None, actual: Observation,
           *, formal: bool = False) -> None:
    scope.verify()
    _release(views)
    side = (views.wide, views.drs)[scope.index]
    arm = scope.arm
    f = scope.frozen
    expected = Observation(arm, f.profile, side.bill)
    # E2 freezes whole blocks. A caller cannot narrow one arm to an
    # unregistered subset, including an absent target that skips repair.
    if driver is not None and driver.guidance.repair.assignment.targets:
        raise ValueError("unregistered target for a whole-block comparison")
    if (type(actual) is not Observation or actual != expected
            or json.dumps(asdict(actual), sort_keys=True) != json.dumps(asdict(expected), sort_keys=True)
            or f.plan.allocation.shares[scope.index].source != side.bill
            or scope.memory != side.memory or scope.memory.kind != "text"
            or arm.system != SYSTEM_NAME or arm.arm != side.bill.arm
            or arm.skills is not False or arm.retrieval != "local3+2"):
        raise ValueError("unregistered route, policy or learning material")
    if driver is not None and (driver.guidance.store.root != side.store
                               or driver.guidance.request != side.request
                               or driver.guidance.repair.decisions != ("live" if formal else "recorded")):
        raise ValueError("unregistered repair guidance")
    side.verify()


def _run(plan: FrozenPlan, views: BranchViews, drivers: Drivers, *, formal: bool = False) -> GroupReport:
    rows: list[ResultRow] = []
    observations: list[tuple[str, str, str]] = []
    release = sha256(views.record()).hexdigest()

    def inspect(scope: RunScope, stage: str, driver: RsiEdaDriver | None) -> None:
        live = drivers.observe(scope)
        observations.append((scope.session, stage, _digest(live)))
        _check(scope, views, driver, live, formal=formal)

    def execute(scope: RunScope) -> ArmRun:
        try:
            driver = drivers.rsi_eda(scope)
        except Exception as exc:
            return ArmRun(scope, "invalid", plan.plan.order.service, Resources(),
                          str(exc) or "configuration unavailable")
        if isinstance(driver, StartupFailure):
            if driver.session != scope.session or type(driver.cost) is not Resources:
                # No attributable receipt. Let E08 keep the cost unknown.
                raise ValueError("unbound startup receipt")
            try:
                inspect(scope, "before", None)
            except Exception as exc:
                return ArmRun(scope, "invalid", driver.service, driver.cost,
                              str(exc) or "unregistered startup")
            # Only E08 may authorize a retry, after checking the service,
            # remaining quotas, attempt number and absence of any output.
            return ArmRun(scope, "infrastructure", driver.service, driver.cost, driver.reason)
        try:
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
                    evidence = (None if attempt.status == "infrastructure"
                                else drivers.evidence(attempt.scope))
                except Exception as exc:
                    evidence = None
                    observations.append((attempt.scope.session, "evidence_error", str(exc)))
                rows.append(build_row(plan, attempt, evidence))
        paired = summarize_pairs(plan, tuple(rows))
        group = GroupReport(plan, release, tuple(rows), paired, _accounts(plan, views, paired),
                            observations=tuple(observations), formal=formal)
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
                           tuple(observations), formal=formal)


@dataclass(frozen=True)
class _Contacts:
    route: str
    samples: tuple[Material, ...]
    touched: frozenset[str]
    origin: str = "development"


def _edited_scene(scene: Scene, role: str, kind: str, delta: int) -> Scene:
    """A translation moves every placement of the edited source."""
    _check_move(scene, role, kind, delta)
    moved, = (f for f in scene.features if f.role == role)
    return replace(scene, features=tuple(
        replace(f, points=tuple((x + delta, y) for x, y in f.points))
        if f.source == moved.source else f for f in scene.features))


def _wide_contacts(route: str, prefix: Prefix, grid: GridPolicy, version: str) -> _Contacts:
    """Reopen approved samples plus the original geometry of every rejected revision."""
    selection = select_claim(prefix, Branch(prefix.digest, (), ()), Budget(0))
    admitted, touched = development_history(selection)
    samples = list(admitted)
    state = prefix.state
    for batch in state["batches"]:
        for pick, task in zip(batch["plan"]["selected"], batch["tasks"], strict=True):
            ref = checked_path(Path(task["archive"]["path"]))
            record = json.loads(read_proof(ref, task["archive"]["digest"]))
            for step in record["steps"]:
                path = checked_path(ref.parent.parent / f'initial-{step["revision"]}.json')
                digest = step["input_digest"]
                if state["evidence"].get(str(path)) != digest or record["artifacts"].get(str(path)) != digest:
                    raise ValueError("unbound Wide contact")
                scene = _recorded_scene(json.loads(read_proof(path, digest))["scene"])
                if scene_signature(scene, grid, version).digest != step["signature"]:
                    raise ValueError("changed Wide contact")
                if step["result"]["status"] != "ADMITTED":
                    source = Provenance(task["task_id"], pick["seed"]["purpose"],
                                        canonical_digest(scene), "development", "offline")
                    samples.append(Material(source, scene, digest, 0))
            if trial := record.get("candidate"):
                action = record["action"]
                path = checked_path(Path(trial["gds"]))
                gds = trial["gds_sha256"]
                if (action["parent"] != digest or action["number"] != 1
                        or record["artifacts"].get(str(path)) != gds
                        or state["evidence"].get(str(path)) != gds
                        or json.loads(read_proof(path, gds)) != {"controlled": True, "action": action}):
                    raise ValueError("unbound Wide candidate")
                candidate = _edited_scene(scene, action["role"], action["kind"], action["delta"])
                touched.add(scene_signature(candidate, grid, version).digest)
                source = Provenance(task["task_id"], pick["seed"]["purpose"],
                                    canonical_digest(candidate), "development", "offline")
                samples.append(Material(source, candidate, gds, 0))
    return _Contacts(route, tuple(samples), frozenset(touched))


def _paired_contacts(views: BranchViews) -> tuple[_Contacts, _Contacts]:
    """Recover P99 inputs even if the pair failed or the branch later stalled."""
    side = views.drs
    policy = json.loads(read_proof(side.registration, side.policy_digest))
    index = json.loads(read_proof(side.index, side.digest))
    touched = {policy["baseline"]}
    held = _Contacts("validation", (), frozenset(policy["validation"]), "acceptance")
    if not index["counts"]["planned"]:
        if index.get("registration_digest") or index.get("events") or index.get("arms"):
            raise ValueError("unaccounted discovery inputs")
        return _Contacts("DRS", (), frozenset(touched)), held
    registration = checked_path(side.index.parent / "registration.json")
    digest = index["registration_digest"]
    if index["artifacts"].get(str(registration)) != digest:
        raise ValueError("unbound discovery registration")
    plan, baseline, endpoints, cases, refs = json.loads(read_proof(registration, digest))
    design = policy["design"]
    if (plan["design"] != design or canonical_digest(baseline) != policy["baseline"]
            or endpoints != policy["endpoints"] or refs != policy["refs"]
            or [c["material"]["input_digest"] for c in cases] != policy["validation"]):
        raise ValueError("changed discovery inputs")
    source = Provenance("discovery", baseline["family"], policy["baseline"], "development", "offline")
    scenes = [_recorded_scene(baseline["scene"])]
    grid = GridPolicy(rule_bundle=design["bundle"], x_period=1, y_period=1)
    if arms := index.get("arms"):
        if arms["baseline"] != baseline or [a["side"] for a in arms["arms"]] != ["C", "T"]:
            raise ValueError("changed discovery origins")
        for arm in arms["arms"]:
            scene = _recorded_scene(arm["scene"])
            if (arm["baseline"] != source.material_digest or arm["family"] != source.family_id
                    or scene_signature(scene, grid, "v1").digest != arm["signature"]):
                raise ValueError("changed discovery start")
            shapes = tuple(replace(f, points=tuple((x + design["delta"], y) for x, y in f.points))
                           if f.role == design["role"] else f for f in scene.features)
            scenes.extend((scene, replace(scene, features=shapes)))
    elif index["events"]:
        raise ValueError("unverifiable discovery geometry")
    touched.update(event["gds_digest"] for event in index["events"])
    touched.update(index.get("reports", ()))
    touched.update(scene_signature(scene, grid, "v1").digest for scene in scenes)
    samples = [Material(source, scene, canonical_digest(scene), 0) for scene in scenes]
    if index["validation"] and [row["case"] for row in index["validation"]["rows"]] != cases:
        raise ValueError("changed validation materials")
    validation = []
    for case in cases:
        raw = case["material"]
        validation.append(Material(Provenance(**raw["source"]), _recorded_scene(raw["scene"]),
                                   raw["input_digest"], raw["generation_cost"]))
    return _Contacts("DRS", tuple(samples), frozenset(touched)), replace(held, samples=tuple(validation))


def _disclosure(plan: FrozenPlan, contacts: list[_Contacts]) -> None:
    """The E01 split check against actual learning contacts, across rule grids."""
    split = plan.plan.split
    groups = _source_groups(split.sources + tuple(s.source for c in contacts for s in c.samples))
    inputs = {i.block: i for i in plan.profile.inputs}
    blocks = [(b.name, b.material, b.split) for b in split.materials]
    blocks.extend((p.sample.source.source, p.sample, p.split) for p in split.prior)
    # Compare held-out discovery checks with both Wide batches too. A later
    # stall does not undo prior access to their inputs.
    held = next(c for c in contacts if c.origin == "acceptance")
    blocks.extend((sample.source.source, sample, held.origin) for sample in held.samples)
    disclosed = set(split.contacts)
    for contact in contacts:
        if any(sample.source.origin != contact.origin for sample in contact.samples):
            raise ValueError("wrong learning material origin")
        touched_groups = {groups[p] for p in groups if contact.touched.intersection(
            (p.source, p.family_id, p.material_digest))}
        touched_groups.update(groups[s.source] for s in contact.samples)
        for name, material, origin in blocks:
            source = material.source
            identity = {source.material_digest, material.input_digest, canonical_digest(material.scene)}
            if origin == "evaluation" and (data := inputs.get(name)):
                identity.update((data.bundle, data.gds, data.rendered_gds, data.report, data.script))
                identity.add(scene_signature(material.scene, split.grid, split.registry_version).digest)
            related = groups[source] in touched_groups or bool(contact.touched.intersection(identity))
            if not related:
                related = any(sample.input_digest in identity or sample.source.material_digest in identity
                              or canonical_digest(sample.scene) in identity
                              or _near(material.scene, sample.scene, split.near_dbu)
                              for sample in contact.samples)
            if related:
                if origin != contact.origin:
                    raise ValueError(f"learning contact: {name} with {contact.route} inputs")
                disclosed.add(source.source)

    # Even a refused historical placement can link a touched family to an
    # otherwise unseen block. Replay E01's propagation without changing its log.
    if disclosed != set(split.contacts):
        families = Registry(split.grid, split.registry_version, split.near_dbu, split.sources,
                            tuple(sorted(disclosed)), split.uses)
        families.history.extend(split.prior)
        actual = audit_splits(split.materials, families, split.exposures)
        hidden = sorted(set(split.unseen) - set(actual.unseen))
        if hidden:
            raise ValueError(f"undisclosed learning contact via history: {hidden}")


def check_formal_contacts(plan: FrozenPlan, contacts: tuple[_Contacts, ...]) -> None:
    """Run the E01 disclosure check on driver-derived formal learning contacts.

    The formal artifacts do not use the controlled proof layout, so a formal
    driver supplies the contacts it read; the split disclosure check is the
    same one the controlled E11 path runs.
    """
    _disclosure(plan, list(contacts))


def _check_formal_contacts(plan: FrozenPlan, views: BranchViews) -> None:
    """Disclose the pinned formal W prefix, continue_wide and paired_drs originals."""
    from rsi_eda.evaluation.formal_contacts import formal_paired_contacts, formal_wide_contacts

    registration = json.loads(read_proof(views.wide.registration, views.wide.policy_digest))
    if (registration.get("formal") is not True or registration.get("controlled") is not False
            or registration.get("system") != SYSTEM_NAME):
        raise ValueError("not a formal branch registration")
    prefix = checked_path(Path(str(registration["path"])))
    if prefix.name != "prefix.json":
        raise ValueError("not a formal branch registration")
    index_sha = str(registration["index_sha"])
    contacts = [formal_wide_contacts("prefix", checked_path(prefix.parent / "index.json"),
                                     index_sha)]
    if not views.wide.stalled:
        evidence = getattr(views.wide, "evidence_sha", "")
        if (not isinstance(evidence, str) or len(evidence) != 64
                or any(c not in "0123456789abcdef" for c in evidence)):
            raise ValueError("unpinned formal Wide evidence")
        joint = checked_path(views.wide.index.parent / "index.json")
        contacts.append(formal_wide_contacts("continue_wide", joint, evidence))
    contacts.extend(formal_paired_contacts(
        views.drs.index, views.drs.digest, prefix=str(registration["prefix"]),
        index_sha=index_sha))
    _disclosure(plan, contacts)


def _check_contacts(plan: FrozenPlan, views: BranchViews, prefix: Prefix) -> None:
    """Combine frozen E01 provenance with actual E11 evidence across rule grids."""
    key = next(s["key"] for b in prefix.state["batches"] for s in b["samples"])
    grid = GridPolicy(**key["grid"])
    contacts = [_wide_contacts("prefix", prefix, grid, key["version"]), *_paired_contacts(views)]
    if not views.wide.stalled:
        wide = restore_prefix(views.wide.index, views.wide.digest)
        contacts.append(_wide_contacts("continue_wide", wide, grid, key["version"]))
    _disclosure(plan, contacts)


def _layout(plans: tuple[FrozenPlan, FrozenPlan], views: BranchViews, *,
            allow_partial: bool = False, formal: bool = False) -> dict[str, str]:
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
    views.verify()
    for plan in good:
        _check_bills(plan, views)
    roots = tuple(path for p in good for path in (p.registry.archive, p.registry.pins))
    guard = [views.release.parent, views.drs.registration.parent]
    registration = checked_path(views.wide.registration).read_bytes()
    if sha256(registration).hexdigest() != views.wide.policy_digest:
        raise ValueError("invalid branch registration")
    prefix = checked_path(Path(json.loads(registration)["path"]))
    opened = restore_prefix(prefix, views.wide.bill.prefix)
    state = opened.state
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
    if good:
        from rsi_eda.evaluation.formal_branches import FormalBranchViews

        if formal and isinstance(views, FormalBranchViews):
            _check_formal_contacts(good[0], views)
        else:
            _check_contacts(good[0], views, opened)
    return rejected


def run_e2(manifests: tuple[FrozenPlan, FrozenPlan], branch_views: BranchViews,
           drivers: Drivers, *, formal: bool = False) -> ExperimentReport:
    rejected = _layout(manifests, branch_views, allow_partial=True, formal=formal)

    def admitted(plan: FrozenPlan) -> GroupReport:
        if error := rejected.get(plan.ref.key):
            return GroupReport(plan, sha256(branch_views.record()).hexdigest(), (), None, (), error,
                               formal=formal)
        return _run(plan, branch_views, drivers, formal=formal)

    repair, total = manifests
    first = admitted(repair)
    second = admitted(total)
    # The second group's callbacks may have invalidated earlier receipts.
    if not first.error:
        try:
            first.verify(branch_views)
        except (ValueError, OSError, TypeError, LookupError, AttributeError) as exc:
            first = replace(first, paired=None, accounts=(), error=str(exc) or type(exc).__name__)
    return ExperimentReport(branch_views.wide.bill.prefix, (first, second),
                            controlled=not formal, formal=formal)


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
                evidence: Callable[[RunScope], Evidence], *, formal: bool = False) -> GroupReport:
    plan.audit()
    group = GroupReport(plan, sha256(views.record()).hexdigest(), (), None, (), formal=formal)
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
        proof = None if scope.session in missing or attempt.status == "infrastructure" else evidence(scope)
        rows.append(build_row(plan, attempt, proof))
    paired = summarize_pairs(plan, tuple(rows))
    group = replace(group, rows=tuple(rows), paired=paired, accounts=_accounts(plan, views, paired),
                    observations=observed)
    group.verify(views)
    return group


def read_e2(manifests: tuple[FrozenPlan, FrozenPlan], views: BranchViews,
            evidence: Callable[[RunScope], Evidence], *, formal: bool = False) -> ExperimentReport:
    """Read the two sealed groups without an actor or a repair/score runner."""
    views.verify()
    _layout(manifests, views, formal=formal)
    repair, total = manifests
    first = _read_group(repair, views, evidence, formal=formal)
    second = _read_group(total, views, evidence, formal=formal)
    first.verify(views)
    return ExperimentReport(views.wide.bill.prefix, (first, second),
                            controlled=not formal, formal=formal)
