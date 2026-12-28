"""E11 formal forks: a settled formal prefix into continue_wide and paired_drs.

The controlled E11 path replays a recording; this path takes the two live
learning increments from the caller's drivers (continue Wide, run one formal
paired-DRS increment) under one registered, equal increment budget.  Every
record written here carries ``formal=True, controlled=False``.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from rsi_eda import SYSTEM_NAME
from rsi_eda.actor.session import Service
from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import (
    ClaimRegistration, FormalDesign, FormalFreeze, FormalManifest, FormalPolicy, FormalRunResult,
    PairBooking,
)
from rsi_eda.drs.formal_run import run_formal_drs
from rsi_eda.drs.formal_runtime import FormalRuntime
from rsi_eda.drs.formal_settlement import FormalLearn
from rsi_eda.drs.formal_source import FormalPrefix
from rsi_eda.drs.formal_validation import (
    FormalP09Plan, IndependentCase, IndependentRow, RescoreResult,
)
from rsi_eda.evaluation.branches import _cost, _feedback, _history, _registry
from rsi_eda.evaluation.budgets import Exploration, Resources
from rsi_eda.evaluation.manifest import Memory, checked_path, check_locations
from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.evidence import resolve_evidence
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.memory.view import ViewPolicy, export_view
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide.admission import Slot
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.explore import Audit, Registry as ExploreRegistry
from rsi_eda.wide.formal_w import (
    admit_formal_slots, close_formal_wide, dispatch_formal_wide, formal_wide_approvals,
    launch_joint_formal,
)
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.wide.run import restore_joint
from rsi_eda.wide.workers import DeepSeekActor


@dataclass(frozen=True)
class FormalForkPrefix:
    """A settled formal W99 prefix whose fork inputs were verified."""

    ref: Path
    digest: str
    index: Path
    index_sha: str
    reserved: Resources
    spent: Resources


@dataclass(frozen=True)
class WideIncrement:
    """The continue_wide driver's sealed next prefix (``stalled`` when cut short)."""

    index: Path
    stalled: tuple[str, ...] = ()
    evidence_sha: str = ""


@dataclass(frozen=True)
class DrsIncrement:
    """The paired_drs driver's formal DRS index (``stalled`` when cut short)."""

    index: Path
    stalled: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormalForkDrivers:
    """The live learning increments of one fork, called with (P, increment, output)."""

    wide: Callable[[Prefix, Resources, Path], WideIncrement]
    drs: Callable[[Prefix, Resources, Path], DrsIncrement]


@dataclass(frozen=True)
class FormalForkPolicy:
    """Where the fork writes, what one arm may spend, and its settlement rules."""

    output: Path
    increment: Resources
    rules: SettlementPolicy


def load_formal_prefix(ref: Path, expected_digest: str, index_sha: str) -> FormalForkPrefix:
    """Verify the formal W99 prefix P before it is forked.

    The prefix must be the formal ``prefix.json`` (never the controlled
    recording) with its ``index.json`` carrying the registered pin; W99's own
    history, feedback, settlement and cost audits are replayed on P.
    """
    ref = checked_path(ref)
    if ref.name != "prefix.json":
        raise ValueError("not a formal prefix")
    index = checked_path(ref.parent / "index.json")
    if not index.is_file() or sha256(index.read_bytes()).hexdigest() != index_sha:
        raise ValueError("formal prefix index differs from its pin")
    prefix = restore_prefix(ref, expected_digest)
    record = json.loads(index.read_bytes())
    if (record.get("version") != 1 or record.get("prefix") != str(ref)
            or record.get("digest") != expected_digest):
        raise ValueError("formal prefix index does not bind this prefix")
    _history(prefix)
    _feedback(prefix)
    reserved, spent = _cost(prefix)
    batches = prefix.state["batches"]
    if (not batches
            or any(sample["split"] != "development"
                   for batch in batches for sample in batch["samples"])):
        raise ValueError("not a development-only formal prefix")
    return FormalForkPrefix(ref, expected_digest, index, index_sha, reserved, spent)


@dataclass(frozen=True)
class FormalBranchView:
    session: str
    store: Path
    request: BindingRequest
    memory: Memory
    bill: Exploration
    index: Path
    digest: str
    stalled: tuple[str, ...]
    registration: Path
    policy_digest: str
    evidence_sha: str = ""

    @property
    def release(self) -> Path:
        return self.registration.parent / "releases" / self.session

    @property
    def unused(self) -> Resources:
        if self.bill.spent is None:
            raise ValueError("missing branch spend")
        return self.bill.increment - self.bill.spent

    def record(self) -> bytes:
        return canonical_bytes((self.session, str(self.store), self.memory, self.bill, self.stalled,
                                self.policy_digest, str(self.index), self.digest,
                                self.evidence_sha))

    def verify(self) -> None:
        directory = checked_path(self.registration).parent
        if (self.index.parent != self.store.parent or self.store.parent.parent != directory
                or self.store.name != "memory" or self.memory.read_only != (str(self.store),)
                or self.memory.kind != "text"
                or sha256(checked_path(self.index).read_bytes()).hexdigest() != self.digest
                or sha256(self.registration.read_bytes()).hexdigest() != self.policy_digest
                or checked_path(self.store.parent / "branch.json").read_bytes() != self.record()):
            raise ValueError("branch evidence changed")
        if (not checked_path(self.release).is_file()
                or self.release.read_bytes() != sha256(self.record()).hexdigest().encode()):
            raise ValueError("prefix or branch release mismatch")
        plan = json.loads(self.registration.read_bytes())
        arms = ("continue_wide", "paired_drs")
        index = arms.index(self.bill.arm)
        if (plan["system"] != SYSTEM_NAME or plan["controlled"] is not False
                or plan["formal"] is not True
                or plan["sessions"][index] != self.session
                or self.store.parent.name != ("W", "D")[index]
                or plan["prefix"] != self.bill.prefix or self.bill.verified is not True
                or plan["registry"] != _registry(self.request.registry)
                or self.bill.stalled != bool(self.stalled) or self.bill.spent is None
                or Resources(**plan["increment"]) != self.bill.increment):
            raise ValueError("branch registration mismatch")
        self.bill.spent.check_drc()
        self.bill.increment - self.bill.spent
        prefix = restore_prefix(checked_path(Path(plan["path"])), self.bill.prefix)
        _feedback(prefix)
        if _cost(prefix) != (self.bill.reserved_prefix, self.bill.spent_prefix):
            raise ValueError("prefix cost mismatch")
        commit = prefix.state["commit"]
        if index == 0 and not self.stalled:
            wide = restore_prefix(self.index, self.digest)
            _feedback(wide)
            commit = wide.state["commit"]
            if _cost(wide)[1] != self.bill.spent or Path(wide.state["memory"]) != self.store:
                raise ValueError("Wide cost or output mismatch")
            if self.evidence_sha:
                joint = checked_path(self.index.parent / "index.json")
                if sha256(joint.read_bytes()).hexdigest() != self.evidence_sha:
                    raise ValueError("Wide evidence pin differs")
        elif index == 0:
            if self.bill.spent != Resources() or self.evidence_sha:
                raise ValueError("unexpected stalled Wide charges")
        else:
            if self.evidence_sha:
                raise ValueError("unexpected paired evidence pin")
            cost, published = _formal_paired_cost(self.index, plan)
            if cost != self.bill.spent:
                raise ValueError("wrong paired evidence")
            if published:
                commit = published
        m = self.memory
        store = ObjectStore(checked_path(self.store))
        tip = read_pointer(store)
        if (commit != m.commit or (tip.commit_id, tip.snapshot_id, tip.sha256)
                != (m.commit, m.snapshot, m.source_digest)):
            raise ValueError("different branch tip")
        expected = BindingRequest("evaluation", self.request.registry, "rank-v1",
                                  SnapshotRef(m.snapshot, m.source_digest), m.commit,
                                  m.view_id, m.view_digest)
        bound = bind(expected, store, None)
        view = json.loads(store.read_path(f"views/{m.view_id}.json"))
        if (self.request != expected or bound.status != "LOADED"
                or tuple((r.experience_id, r.revision) for r in bound.entries) != m.revisions
                or view["visible_sha256"] != m.visible_digest or view["kind"] != "text"):
            raise ValueError("unreadable branch binding")


def _formal_paired_cost(index: Path, plan: dict[str, object]) -> tuple[Resources, str]:
    """Check the formal DRS index is bound to this fork and read its spend."""
    pair = json.loads(checked_path(index).read_bytes())
    if (pair.get("formal") is not True or pair.get("controlled") is not False
            or pair.get("pending") or pair.get("prefix") != plan["prefix"]
            or pair.get("index_sha") != plan["index_sha"]):
        raise ValueError("pending or unbound paired evidence")
    ledger = pair["ledger"]
    spent = pair["spent"]
    if (ledger["spent"] != spent or ledger["remaining"] != pair["remaining"]
            or type(spent) is not int or spent < 0):
        raise ValueError("unverifiable paired charges")
    learn = pair.get("learn") or {}
    cost = Resources(api=int(learn.get("published") is True), drc=spent,
                     drc_started=spent, drc_completed=spent)
    receipt = pair.get("receipt") or {}
    published = receipt.get("commit_id") if receipt.get("status") == "PUBLISHED" else ""
    return cost, str(published or "")


@dataclass(frozen=True)
class FormalBranchViews:
    wide: FormalBranchView
    drs: FormalBranchView

    @property
    def release(self) -> Path:
        return self.wide.registration.parent / "release.json"

    def record(self) -> bytes:
        return canonical_bytes(dict(system=SYSTEM_NAME, controlled=False, formal=True,
                                    policy=self.wide.policy_digest,
                                    branches=[sha256(v.record()).hexdigest()
                                              for v in (self.wide, self.drs)]))

    def verify(self) -> None:
        w, d = self.wide, self.drs
        if (w.registration != d.registration or w.policy_digest != d.policy_digest
                or w.session == d.session or w.store == d.store
                or (w.bill.arm, d.bill.arm) != ("continue_wide", "paired_drs")
                or w.bill.increment != d.bill.increment or w.bill.prefix != d.bill.prefix
                or checked_path(self.release).read_bytes() != self.record()):
            raise ValueError("inconsistent E2 branch release")
        w.verify()
        d.verify()


def _publish(index: Path, session: str, bill: Exploration, rules: SettlementPolicy,
             registration: Path, policy_digest: str, stalled: tuple[str, ...] = (),
             evidence_sha: str = "") -> FormalBranchView:
    store = ObjectStore(index.parent / "memory")
    tip = read_pointer(store)
    ref = SnapshotRef(tip.snapshot_id, tip.sha256)
    snap = verify_snapshot(store, ref, rules.registry)
    refs = sorted({ref_id for item in snap.entries for ref_id in item.value.evidence_refs})
    view = export_view(snap, ViewPolicy("text"), resolve_evidence(refs, rules.archive, rules.permits))
    raw = canonical_bytes(view)
    digest = sha256(raw).hexdigest()
    folder = store.root / "views"
    folder.mkdir()
    with (folder / f"{view.view_id}.json").open("xb") as stream:
        stream.write(raw)
    memory = Memory(tip.snapshot_id, tip.commit_id, tip.sha256, view.view_id, digest,
                    view.visible_sha256, view.kind, view.permitted_revisions, (str(store.root),))
    request = BindingRequest("evaluation", rules.registry, "rank-v1", ref, tip.commit_id,
                             view.view_id, digest)
    side = FormalBranchView(session, store.root, request, memory, bill, index,
                            sha256(index.read_bytes()).hexdigest(), stalled,
                            registration, policy_digest, evidence_sha)
    with (index.parent / "branch.json").open("xb") as out:
        out.write(side.record())
    if sha256(registration.read_bytes()).hexdigest() != policy_digest:
        raise ValueError("registration changed")
    with side.release.open("xb") as pin:
        pin.write(sha256(side.record()).hexdigest().encode())
    side.verify()
    return side


def fork_formal_e2(prefix_ref: Path, expected_digest: str, index_sha: str,
                   policy: FormalForkPolicy, drivers: FormalForkDrivers) -> FormalBranchViews:
    """Fork a settled formal prefix into the two registered, equal learning arms."""
    loaded = load_formal_prefix(prefix_ref, expected_digest, index_sha)
    p = restore_prefix(loaded.ref, loaded.digest)
    out = checked_path(policy.output)
    increment = policy.increment
    increment.check_drc()
    check_locations((out,), (Path(p.state["memory"]), loaded.ref.parent))
    out.mkdir(mode=0o700)
    sessions = uuid4().hex, uuid4().hex
    registration = out / "policy.json"
    raw = canonical_bytes(dict(path=str(loaded.ref), prefix=loaded.digest,
                               index_sha=loaded.index_sha, controlled=False, formal=True,
                               system=SYSTEM_NAME, registry=_registry(policy.rules.registry),
                               increment=increment, sessions=sessions))
    policy_digest = sha256(raw).hexdigest()
    with registration.open("xb") as stream:
        stream.write(raw)
    (out / "releases").mkdir()

    wide = drivers.wide(p, increment, out / "W")
    w_index = checked_path(wide.index)
    w_evidence = ""
    if wide.stalled:
        if wide.evidence_sha:
            raise ValueError("unexpected pre-stall Wide evidence pin")
        w_cost = Resources()
    else:
        w_prefix = restore_prefix(w_index, sha256(w_index.read_bytes()).hexdigest())
        _feedback(w_prefix)
        if Path(w_prefix.state["memory"]) != w_index.parent / "memory":
            raise ValueError("Wide output store differs from its prefix")
        w_cost = _cost(w_prefix)[1]
        w_evidence = wide.evidence_sha
        if w_evidence:
            joint = w_index.parent / "index.json"
            if (not joint.is_file() or joint.is_symlink()
                    or sha256(joint.read_bytes()).hexdigest() != w_evidence):
                raise ValueError("Wide evidence pin differs")
            joint = checked_path(joint)
            if restore_joint(joint, w_evidence) != w_prefix:
                raise ValueError("Wide joint evidence differs from its prefix")
    w_bill = Exploration("continue_wide", loaded.digest, loaded.reserved, loaded.spent,
                         increment, w_cost, stalled=bool(wide.stalled), verified=True)
    w_view = _publish(w_index, sessions[0], w_bill, policy.rules, registration, policy_digest,
                      tuple(wide.stalled), w_evidence)

    drs = drivers.drs(p, increment, out / "D")
    d_index = checked_path(drs.index)
    d_cost, _ = _formal_paired_cost(d_index, json.loads(raw))
    d_bill = Exploration("paired_drs", loaded.digest, loaded.reserved, loaded.spent,
                         increment, d_cost, stalled=bool(drs.stalled), verified=True)
    d_view = _publish(d_index, sessions[1], d_bill, policy.rules, registration, policy_digest,
                      tuple(drs.stalled))
    w_view.verify()
    views = FormalBranchViews(w_view, d_view)
    (out / "release.json").write_bytes(views.record())
    views.verify()
    return views


def formal_drs_increment(
    prefix: FormalPrefix, *, registration: ClaimRegistration | None, design: FormalDesign,
    booking: PairBooking, manifest: FormalManifest | None, policy: FormalPolicy,
    runtime: FormalRuntime | None, ledger: FormalLedger, output: Path, freeze: FormalFreeze,
    learn: FormalLearn | None = None, validation: tuple[IndependentCase, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult] | None = None,
    p09: FormalP09Plan | None = None, published: tuple[str, ...] = (),
    touched: tuple[str, ...] = (),
) -> DrsIncrement:
    """Run the E11 paired-DRS learning increment from the formal prefix.

    The registered claim, design, booking, freeze and runtime are the caller's;
    this only runs the one formal pair and maps a stalled, invalid or empty
    plan to the branch's stall reasons.
    """
    result: FormalRunResult = run_formal_drs(
        prefix, registration, design, booking, manifest, policy, runtime, ledger, output,
        freeze=freeze, learn=learn, validation=validation, published=published,
        touched=touched, rescore=rescore, p09=p09)
    stalled: tuple[str, ...] = ()
    if result.stalled or result.invalid or result.planned == 0:
        stalled = tuple(result.reasons) or ("no valid paired result",)
    return DrsIncrement(index=result.index, stalled=stalled)


def formal_drs_driver(
    prefix: FormalPrefix, *, registration: ClaimRegistration | None, design: FormalDesign,
    booking: PairBooking, manifest: FormalManifest | None, policy: FormalPolicy,
    runtime: FormalRuntime | None, ledger: FormalLedger, freeze: FormalFreeze,
    learn: FormalLearn | None = None, validation: tuple[IndependentCase, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult] | None = None,
    p09: FormalP09Plan | None = None, published: tuple[str, ...] = (),
    touched: tuple[str, ...] = (),
) -> Callable[[Prefix, Resources, Path], DrsIncrement]:
    """Bind one loaded formal P and its frozen DRS inputs into a fork driver.

    ``fork_formal_e2`` hands the restored P plus the increment and the
    driver's output directory to each arm; the D driver only accepts the same
    frozen P and forwards every registered claim/design/booking/freeze input
    to :func:`formal_drs_increment` (the booking output must be that path).
    """

    def drs(p: Prefix, increment: Resources, out: Path) -> DrsIncrement:
        if p.digest != prefix.prefix.digest or p.state != prefix.prefix.state:
            raise ValueError("paired DRS driver prefix differs from the frozen P")
        return formal_drs_increment(
            prefix, registration=registration, design=design, booking=booking,
            manifest=manifest, policy=policy, runtime=runtime, ledger=ledger, output=out,
            freeze=freeze, learn=learn, validation=validation, rescore=rescore, p09=p09,
            published=published, touched=touched)

    return drs


def formal_wide_increment(
    root: Path, manifest: str, base: BatchPlan, registry: ExploreRegistry, audit: Audit,
    service: Service, slots: Callable[[BatchPlan], tuple[Slot, Slot]], actor: DeepSeekActor,
    ledger: Ledger, output: Path, workers: int = 2,
) -> WideIncrement:
    """Run the formal W99 joint batch and close it into a pinned W increment.

    ``launch_joint_formal`` still validates the approved Explore request and
    derives the joint plan; the slot callback supplies the two registered
    admission slots for that plan, ``admit_formal_slots``/``formal_wide_approvals``
    authorise the DeepSeek workers under the same ``manifest`` before
    ``dispatch_formal_wide`` sends anything, and ``close_formal_wide`` seals
    the next prefix with its joint index pin.
    """
    sealed: list[Prefix] = []

    def dispatch(plan: BatchPlan) -> None:
        first, second = slots(plan)
        traces = admit_formal_slots(plan, first, second, ledger)
        approvals = formal_wide_approvals(plan, traces, actor, manifest)
        dispatch_formal_wide(plan, traces, actor, approvals, workers)
        sealed.append(close_formal_wide(plan, root, manifest, output))

    launch_joint_formal(root, manifest, base, registry, audit, service, dispatch)
    if len(sealed) != 1:
        raise ValueError("joint launch did not dispatch")
    prefix = sealed[0]
    index = prefix.ref.parent / "index.json"
    return WideIncrement(index=prefix.ref, evidence_sha=sha256(index.read_bytes()).hexdigest())
