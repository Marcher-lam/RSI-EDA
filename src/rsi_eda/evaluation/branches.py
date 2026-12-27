"""Controlled forks from a settled W99 recording."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from rsi_eda import SYSTEM_NAME
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.drs.run import Trial, run_drs
from rsi_eda.drs.validation import development_history
from rsi_eda.drs.selection import Branch, Budget, opening_problem, select_claim
from rsi_eda.drs.settlement import fork_controlled
from rsi_eda.evaluation.budgets import Exploration, Resources
from rsi_eda.evaluation.manifest import Memory, checked_path, check_locations, create_record
from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.evidence import resolve_evidence
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.history import load_commit
from rsi_eda.memory.settlement import ReplayContext, SettlementPolicy, replay_settlement
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.memory.view import ViewPolicy, export_view
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.wide.allocation import Demand, Funds, Policy, Previous, plan_batch
from rsi_eda.wide.coverage import read_proof, summarize_batch
from rsi_eda.wide.explore import Cell, CellProposals
from rsi_eda.wide.feedback import Policy as FeedbackPolicy, route_feedback
from rsi_eda.wide.workers import TaskArchive, WorkerFunds
from rsi_eda.wide.run import Recording, run_wide
from rsi_eda.wide.settlement import BatchSettlement, TerminalProof, receipt_identity
from rsi_eda.wide.stopping import Progress, StopPolicy, next_batch
from rsi_eda.wide.signature import scene_signature
from rsi_eda.wide.seeding import Slot, assign


@dataclass(frozen=True)
class ForkPolicy:
    output: Path
    wide: Recording
    recording_digest: str
    branch: Branch
    trial: Trial
    settlement: SettlementPolicy


@dataclass(frozen=True)
class BranchView:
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
                                self.policy_digest, str(self.index), self.digest))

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
        if (plan["system"] != SYSTEM_NAME or plan["controlled"] is not True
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
        # Pending records can appear after the original digest was sealed.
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
        elif index == 0:
            if self.bill.spent != Resources():
                raise ValueError("unexpected stalled Wide charges")
        else:
            pair = json.loads(self.index.read_bytes())
            if (pair["prefix"] != self.bill.prefix or pair["prefix_ref"] != str(prefix.ref)
                    or _paired_cost(self.index) != self.bill.spent):
                raise ValueError("wrong paired evidence")
            receipt = pair["receipt"]
            if receipt and receipt["commit_id"]:
                if receipt["status"] == "PUBLISHED" and not (pair["validation"] or {}).get("passed"):
                    raise ValueError("pending DRS validation")
                commit = receipt["commit_id"]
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


def _registry(registry: FactRegistry) -> str:
    return canonical_digest((registry.facts, sorted(registry.rule_bundles)))


@dataclass(frozen=True)
class BranchViews:
    wide: BranchView
    drs: BranchView

    @property
    def release(self) -> Path:
        return self.wide.registration.parent / "release.json"

    def record(self) -> bytes:
        return canonical_bytes(dict(system=SYSTEM_NAME, controlled=True, formal=False,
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


def _paired_cost(index: Path) -> Resources:
    pair = json.loads(checked_path(index).read_bytes())
    if (pair["controlled"] is not True or pair["formal"] is not False
            or pair["pending"] or pair["artifact_errors"]):
        raise ValueError("pending paired evidence")
    artifacts = pair["artifacts"]
    for path, digest in artifacts.items():
        artifact = checked_path(Path(path))
        if (not artifact.is_relative_to(index.parent)
                or sha256(artifact.read_bytes()).hexdigest() != digest):
            raise ValueError("pair evidence changed")
    events = pair.get("events", [])
    charged = pair["spent"]
    completed = 0
    seen: set[str] = set()
    for event in events:
        key = canonical_digest(event)
        folder = index.parent / "pair" / key
        report = folder / "controlled-report.json"
        raw = json.loads(checked_path(report).read_bytes())
        if (key in seen or raw["event"] != event or raw["controlled"] is not True
                or artifacts.get(str(folder / "layout.gds")) != event["gds_digest"]
                or artifacts.get(str(report)) not in pair["reports"]):
            raise ValueError("unbound paired report")
        seen.add(key)
        completed += int(raw["markers"] is not None)
    if len(events) != charged or len(tuple((index.parent / "pair").glob("*/controlled-report.json"))) != charged:
        raise ValueError("unverifiable paired charges")
    calls = 0
    if pair["receipt"]:
        ticket = pair["receipt"]
        audit = index.parent / "memory/audit/settlements" / (ticket["event_id"] + ".json")
        settled = json.loads(read_proof(audit, artifacts[str(audit)]))
        calls = settled["proposal"]["calls"]
        if (type(calls) is not int or calls != 1 or settled["request_digest"] != ticket["request_digest"]
                or settled["sealed_task"]["origin"] != "drs"):
            raise ValueError("unverified paired Learn charge")
    return Resources(api=calls, drc=charged, drc_started=charged, drc_completed=completed)


def _resources(account: dict[str, int]) -> Resources:
    # W99 counts Actor and Learn calls separately. Geometry generation has its own ledger.
    return Resources(api=account["api"] + account["settlement"],
                     drc=sum(account[k] for k in ("baseline", "initial", "candidate")),
                     attempts=account.get("program", 0), preview=account.get("preview", 0),
                     measure=account.get("measure", 0), sanity=account.get("sanity", 0))


def _cost(prefix: Prefix) -> tuple[Resources, Resources]:
    """Reconcile each W99 account before converting it to the shared units."""
    reserved = spent = Resources()
    previous = None
    for batch in prefix.state["batches"]:
        plan = batch["plan"]
        start, end = plan["remaining"], batch["remaining"]
        if (start.keys() != end.keys() or previous is not None and previous != start
                or any(type(x) is not int or x < 0 for m in (start, end) for x in m.values())):
            raise ValueError("discontinuous Wide spend")
        used: Counter[str] = Counter()
        held: Counter[str] = Counter()
        states: Counter[str] = Counter()
        for task, pick, calls, visible in zip(batch["tasks"], plan["selected"], batch["learn"],
                                              batch["decisions"], strict=True):
            if type(calls) is not int or calls not in (0, 1):
                raise ValueError("invalid settlement fee")
            actual: Counter[str] = Counter()
            for step in task["steps"]:
                charge = Counter(c["purpose"] for c in step["charges"])
                cost = step["cost"]
                if (cost["initial"] != charge["initial"] or cost["baseline"] != charge["baseline"]
                        or cost["generation"] != int(step["attempt_id"] == 0)):
                    raise ValueError("admission spend mismatch")
                actual.update(cost)
            for item in visible["events"]:
                if item["request"]["resource"] == "drc":
                    states[item["state"]] += 1
            actual["settlement"] = calls
            payment = task["spent"].copy()
            actual["candidate"] = payment.pop("drc", 0) - actual["baseline"] - actual["initial"]
            actual.update(payment)
            if any(type(n) is not int or not 0 <= n <= pick["reserved"].get(k, 0)
                   for k, n in actual.items()):
                raise ValueError("slot exceeds reserved spend")
            used.update(actual)
            held.update(pick["reserved"])
        if (held != Counter(plan["reserved"]) or any(n > start.get(k, 0) for k, n in held.items())
                or any(start[k] - used[k] != end[k] for k in start)):
            raise ValueError("Wide spend mismatch")
        previous = end
        usage = _resources(dict(used))
        # Failed admissions can have a charge and no worker launch.
        if states["charged"] > usage.drc:
            raise ValueError("unbound DRC charge")
        usage = replace(usage, drc_started=states["started"], drc_completed=states["completed"])
        usage.check_drc()
        reserved += _resources(plan["reserved"])
        spent += usage
    return reserved, spent


def _publish(index: Path, session: str, bill: Exploration, rules: SettlementPolicy,
             registration: Path, policy_digest: str, stalled: tuple[str, ...] = ()) -> BranchView:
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
    side = BranchView(session, store.root, request, memory, bill, index,
                      sha256(index.read_bytes()).hexdigest(), stalled,
                      registration, policy_digest)
    with (index.parent / "branch.json").open("xb") as out:
        out.write(side.record())
    if sha256(registration.read_bytes()).hexdigest() != policy_digest:
        raise ValueError("registration changed")
    with side.release.open("xb") as pin:
        pin.write(sha256(side.record()).hexdigest().encode())
    side.verify()
    return side


def _feedback(prefix: Prefix) -> None:
    """Rebuild W99's two-slot recording with W08, W11 and W12."""
    state = prefix.state
    progress = Progress()
    for number, batch in enumerate(state["batches"], 1):
        plan = batch["plan"]
        raw = plan["policy"]
        demands = tuple(Demand(Cell(**d["cell"]), d["kind"], d["category"], d["base"], d["goal"],
                               WorkerFunds(**d["cost"]), d["baseline_sha256"])
                        for d in raw["demands"])
        policy = Policy(raw["batch_id"], raw["root"], raw["sampler_version"], raw["batch_size"],
                        raw["max_revisions"], raw["workers"], raw["categories"], demands)
        choices = CellProposals(tuple(d.cell for d in demands), (), plan["archive"])
        rebuilt = plan_batch(Previous(**plan["previous"]), choices, policy, WorkerFunds(**plan["remaining"]))
        rebuilt = replace(rebuilt, spent=WorkerFunds())
        refs = (t["archive"] for t in batch["tasks"])
        archives = tuple(TaskArchive(a["task_id"], a["status"], Path(a["path"]), a["digest"], a["error"])
                         for a in refs)
        report = summarize_batch(rebuilt, archives)
        queues = route_feedback(report, (), FeedbackPolicy(1, 2))
        if (canonical_bytes(rebuilt) != canonical_bytes(plan)
                or canonical_bytes(queues) != canonical_bytes(batch["queues"])
                or canonical_bytes(report.cells) != canonical_bytes(batch["cells"])
                or json.loads(json.dumps([asdict(t) for t in report.tasks], default=str)) != batch["tasks"]):
            raise ValueError("prefix settlement or feedback mismatch")
        proofs = []
        for task in report.tasks:
            key = canonical_digest((policy.batch_id, task.run_id, task.task_id))
            path = Path(state["memory"]) / "audit/wide" / (key + ".terminal")
            proofs.append(TerminalProof(path, state["evidence"][str(path)]))
        settlement = BatchSettlement(rebuilt, archives,
                                     tuple(Settlement(**r) for r in batch["receipts"]),
                                     tuple(batch["learn"]), tuple(proofs))
        params = batch["policy"]
        try:
            stop = StopPolicy(params["target"], params["max_batches"], params["max_empty"],
                              Funds(**params["required"]), params["min_independent"],
                              params["finish_when_stable"])
            if canonical_bytes(stop) != canonical_bytes(params):
                raise ValueError("invalid stopping policy")
            decision = next_batch(settlement, report, queues, stop, WorkerFunds(**batch["remaining"]),
                                  progress, validations=batch["validations"], suggestion=batch["suggestion"])
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("unverified stop policy or settlement") from exc
        if (decision.open_next != (number < len(state["batches"]))
                or list(decision.reasons) != batch["reasons"]
                or canonical_bytes(decision.history) != canonical_bytes(batch["history"])):
            raise ValueError("unfinished or inconsistent prefix settlement")
        progress = decision.history


def _settlement(p: Prefix, rules: SettlementPolicy) -> None:
    state = p.state
    store = ObjectStore(Path(state["memory"]))
    head = state["batches"][0]["plan"]["previous"]["commit"]
    pins = state["evidence"]
    try:
        for b in state["batches"]:
            batch = b["plan"]["policy"]["batch_id"]
            previous = b["plan"]["previous"]
            if (head != previous["commit"]
                    or load_commit(store, head).snapshot_sha256 != previous["snapshot_digest"]):
                raise ValueError("different opening")
            for task, receipt, calls in zip(b["tasks"], b["receipts"], b["learn"], strict=True):
                ticket = Settlement(**receipt)
                key = canonical_digest((batch, task["run_id"], task["task_id"]))
                base = store.root / "audit/wide" / key
                ref = base.with_suffix(".terminal")
                body = json.loads(read_proof(ref, pins[str(ref)]))
                sealed = body["task"]
                step = task["steps"][-1]
                if (pins[str(base.with_suffix(".closed"))] != canonical_digest(dict(terminal=pins[str(ref)]))
                        or pins[str(base)] != body["intent"] or body["calls"] != calls
                        or body["batch"] != batch or body["receipt"] != receipt_identity(ticket)
                        or sealed["origin"] != "wide" or sealed["split"] != "development"
                        or sealed["sealed"] is not True or sealed["revision"] != step["revision"]
                        or sealed["terminal"] != task["archive"]["status"]
                        or sealed["task_id"] != task["task_id"] or sealed["run_id"] != task["run_id"]
                        or sealed["inputs"] != [task["archive"]["digest"], step["signature"]]
                        or any(pins[path] != pin for path, pin in body["evidence"].items())):
                    raise ValueError("unbound terminal")
                intent = json.loads(read_proof(base, pins[str(base)]))
                if (pins[str(base.with_suffix(".started"))] != canonical_digest(body["binding"])
                        or canonical_digest(intent["payload"]) != intent["digest"]
                        or intent["payload"]["binding"] != body["binding"]
                        or int(intent["payload"]["decision"] is not None) != calls):
                    raise ValueError("unbound learning call")
                if ticket.request_digest:
                    path = store.root / "audit/settlements" / f"{ticket.event_id}.json"
                    audit = json.loads(read_proof(path, body["evidence"][str(path)]))
                    required = ("task_id", "run_id", "revision", "origin", "split", "sealed", "evidence")
                    if (audit["sealed_task"] != {k: sealed[k] for k in required}
                            or audit["request_digest"] != ticket.request_digest
                            or audit["original_base"] != previous["commit"]
                            or audit["event_id"] != ticket.event_id):
                        raise ValueError("wrong task settlement")
                    check = replay_settlement(store, ticket.event_id,
                                              ReplayContext(rules.archive, rules.permits, rules.registry))
                    if not check.ok:
                        raise ValueError(check.first_mismatch)
                elif (ticket.status not in ("DENIED", "REJECTED") or ticket.commit_id
                      or ticket.base_commit != previous["commit"]):
                    raise ValueError("unverified early stop")
                if ticket.commit_id:
                    commit = load_commit(store, ticket.commit_id)
                    if (commit.parent_commit_id != head or commit.request_digest != ticket.request_digest
                            or commit.snapshot_id != ticket.snapshot_id or commit.event_id != ticket.event_id):
                        raise ValueError("wrong commit")
                    head = ticket.commit_id
                elif ticket.status not in {"DENIED", "REJECTED", "TRANSFERRED", "CONFLICT"}:
                    raise ValueError("missing publication")
        tip = load_commit(store, head)
        if (head != state["commit"] or tip.snapshot_id != state["snapshot"]["snapshot_id"]
                or tip.snapshot_sha256 != state["snapshot"]["sha256"]):
            raise ValueError("wrong tip")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("unverified prefix settlement") from exc


def _history(p: Prefix) -> None:
    state = p.state
    for b in state["batches"]:
        plan = b["plan"]
        policy = plan["policy"]
        picks = plan["selected"]
        slots = tuple(Slot(i, pick["seed"]["purpose"], 0) for i, pick in enumerate(picks, 1))
        seeds = assign(slots, policy["root"], policy["sampler_version"], policy["batch_id"])
        if (canonical_bytes(seeds) != canonical_bytes(plan["seeds"])
                or len(b["decisions"]) != len(picks) or len(b["tasks"]) != len(picks)
                or not {"claims", "interactions", "disputes"} <= b["queues"].keys()):
            raise ValueError("incomplete prefix history")
        samples = {s["task_id"]: s for s in b["samples"]}
        for task, visible, pick in zip(b["tasks"], b["decisions"], picks, strict=True):
            archive = task["archive"]
            path = Path(archive["path"])
            row = json.loads(read_proof(path, archive["digest"]))
            step = task["steps"][-1]
            if (state["evidence"].get(str(path)) != archive["digest"]
                    or row["task_id"] != pick["seed"]["task_id"]
                    or row["spent"] != task["spent"]
                    or any(row.get(k) != visible.get(k) for k in
                           ("task_id", "status", "decision", "events", "spent", "action", "verdict"))):
                raise ValueError("unbound prefix history")
            if step["status"] == "ADMITTED":
                name = "admission-v{}-t{}.json".format(step["revision"], step["attempt_id"])
                ref = path.parent.parent / name
                proof = json.loads(read_proof(ref, state["evidence"][str(ref)]))
                placement = proof["ready"]["sample"]["placement"]
                if (samples.get(row["task_id"]) != dict(placement, task_id=row["task_id"])
                        or placement["key"]["digest"] != step["signature"]
                        or proof["plan"] != plan):
                    raise ValueError("unbound sample history")


def fork_e2(prefix_ref: Path, expected_digest: str, increment: Resources,
            policy: ForkPolicy) -> BranchViews:
    try:
        p = restore_prefix(checked_path(prefix_ref), expected_digest)
    except ValueError as exc:
        # A stopped batch must restore before its remaining spend can be trusted.
        raise ValueError(f"cannot establish Wide spend from the sealed prefix: {exc}") from exc
    _history(p)
    _settlement(p, policy.settlement)
    _feedback(p)
    wide, rules, out = policy.wide, policy.settlement, policy.output
    if any(permit not in rules.permits for permit in policy.branch.permits):
        raise ValueError("unregistered selection permission")
    batches = p.state["batches"]
    prior = wide.plan.previous
    samples = [item for b in batches for item in b["samples"]]
    families: dict[str, set[str]] = {}
    for batch in batches:
        for cell in batch["cells"]:
            families.setdefault(cell["cell"], set()).update(cell["families"])
    if (p.ref.name != "controlled-prefix.json" or not samples
            or any(item["split"] != "development" for item in samples)
            or any(len(b["receipts"]) != len(b["tasks"]) for b in batches)
            or policy.branch.prefix_digest != p.digest
            or prior.commit != p.state["commit"] or prior.snapshot_digest != p.state["snapshot"]["sha256"]
            or prior.facts != (p.digest,)
            or prior.propositions != tuple(c["claim_id"] for b in batches for c in b["queues"]["claims"])
            or len(prior.independent) != len(families)
            or dict(prior.independent) != {k: len(v) for k, v in families.items()}
            or any(b["plan"]["policy"]["batch_id"] == wide.plan.policy.batch_id for b in batches)
            or out.resolve().is_relative_to(Path(p.state["memory"]).resolve())):
        raise ValueError("not a controlled continuation of the registered prefix")
    check_locations((out,), (Path(p.state["memory"]), p.ref.parent,
                              *(task.archive.path.parent.parent for task in wide.tasks)))
    increment.check_drc()
    observed = sha256(json.dumps(asdict(wide), default=str, sort_keys=True, allow_nan=False).encode())
    if observed.hexdigest() != policy.recording_digest:
        raise ValueError("mismatched next Wide recording")
    initial = select_claim(p, policy.branch, Budget(increment.drc),
                           policy=rules, design=policy.trial.design)
    development_history(initial)
    seen = {step["signature"] for batch in batches for task in batch["tasks"]
            for step in task["steps"]}
    if any(sample["key"]["grid"] != asdict(wide.grid) or sample["key"]["version"] != wide.version
           for sample in samples):
        raise ValueError("different signature policy")
    for task in wide.tasks:
        for record in task.revisions:
            signature = scene_signature(record.scene, wide.grid, wide.version).digest
            if signature in seen:
                raise ValueError("duplicate development signature from the settled prefix")
            seen.add(signature)
    held = _resources(asdict(wide.plan.reserved))
    short = any(a > b for a, b in zip(held.quotas(), increment.quotas()))
    reserved, spent = _cost(p)
    out.mkdir(mode=0o700)
    sessions = uuid4().hex, uuid4().hex
    registration = out / "policy.json"
    raw = canonical_bytes(dict(path=str(p.ref), prefix=p.digest, controlled=True,
                               system=SYSTEM_NAME, registry=_registry(rules.registry),
                               increment=increment, sessions=sessions,
                               wide=policy.recording_digest, branch=policy.branch,
                               design=policy.trial.design, baseline=policy.trial.baseline.digest,
                               refs=policy.trial.refs, revision=policy.trial.revision,
                               endpoints=policy.trial.endpoints, permits=rules.permits,
                               validation=[c.material.input_digest for c in policy.trial.cases]))
    policy_digest = sha256(raw).hexdigest()
    with registration.open("xb") as stream:
        stream.write(raw)
    (out / "releases").mkdir()
    w_stall: tuple[str, ...] = ()
    if short:
        w_stall = ("insufficient batch budget",)
        (out / "W").mkdir()
        fork_controlled(p, out / "W/memory", rules.registry)
        index = out / "W/index.json"
        index.write_bytes(canonical_bytes(dict(stalled=w_stall, artifacts={})))
        w_cost = Resources()
    else:
        w = run_wide(wide, ObjectStore(Path(p.state["memory"])), policy=rules, output=out / "W",
                     expected_digest=policy.recording_digest, workers=1)
        index = w.prefix.ref
        _, w_cost = _cost(w.prefix)
    w_bill = Exploration("continue_wide", p.digest, reserved, spent, increment, w_cost,
                         stalled=bool(w_stall), verified=True)
    w_view = _publish(index, sessions[0], w_bill, rules, registration, policy_digest, w_stall)

    d_index, d_cost, stalled = _paired_branch(p, increment, policy)
    d_bill = Exploration("paired_drs", p.digest, reserved, spent, increment, d_cost,
                         stalled=bool(stalled), verified=True)
    d_view = _publish(d_index, sessions[1], d_bill, rules, registration, policy_digest, stalled)
    w_view.verify()
    views = BranchViews(w_view, d_view)
    create_record(views.release, views.record())
    views.verify()
    return views


def _paired_branch(p: Prefix, increment: Resources,
                   policy: ForkPolicy) -> tuple[Path, Resources, tuple[str, ...]]:
    # P99 registers one four-check slot. Reserve a separate logical call for Learn.
    out, rules = policy.output, policy.settlement
    stalled: tuple[str, ...]
    if not increment.api and increment.drc >= 4 and policy.branch.candidates:
        index = out / "D/index.json"
        stalled = ("api:1",)
        empty = dict.fromkeys(("planned", "valid", "supported", "refuted", "inconclusive",
                               "invalid", "confounded"), 0)
        create_record(index, canonical_bytes(dict(
            controlled=True, formal=False, prefix=p.digest, prefix_ref=str(p.ref), artifacts={},
            artifact_errors={}, counts=empty, spent=0, remaining=increment.drc, stalled=stalled,
            events=(), pending="", receipt=None, validation=None)))
        fork_controlled(p, out / "D/memory", rules.registry)
        return index, Resources(), stalled
    result = run_drs(p, policy.branch, Budget(min(4, increment.drc)), policy.trial, out / "D", rules)
    if result.pending:
        raise ValueError("pending DRS release: " + result.pending)
    d_cost = _paired_cost(result.index)
    if d_cost.drc != result.spent:
        raise ValueError("unverifiable paired charges")
    if not result.planned:
        fork_controlled(p, out / "D/memory", rules.registry)
        stalled = result.stalled
    else:
        rest = tuple(c for c in policy.branch.candidates if c != policy.trial.claim)
        # Source eligibility still comes from P. Check its claims against D's released tip.
        store = ObjectStore(out / "D/memory")
        tip = read_pointer(store)
        current = bind(BindingRequest("repair", rules.registry, expected_commit=tip.commit_id,
                                      snapshot_ref=SnapshotRef(tip.snapshot_id, tip.sha256)), store, None)
        reasons = tuple(opening_problem(current, c, rules, policy.trial.design) for c in rest)
        eligible = tuple(c for c, reason in zip(rest, reasons) if not reason)
        tail = replace(policy.branch, candidates=eligible, history=("wide", "paired_drs"))
        selection = select_claim(p, tail, Budget(increment.drc - result.spent),
                                 policy=rules, design=policy.trial.design)
        if selection.claim:
            if increment.api > d_cost.api:
                raise ValueError("additional eligible pair requires a registered trial")
            stalled = ("api:1",)
        else:
            stalled = tuple(dict.fromkeys(r for r in reasons + selection.missing if r))
    return result.index, d_cost, stalled
