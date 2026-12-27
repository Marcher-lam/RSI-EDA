"""Hand off controlled, sealed counterexamples to Learn and L99 in a private fork."""
import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.drs.admission import PairAdmission
from rsi_eda.drs.intervention import ArmEvidence
from rsi_eda.drs.protocol import PairPlan
from rsi_eda.drs.judgment import judge_pair
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import admit_learning
from rsi_eda.memory.evidence import resolve_evidence
from rsi_eda.memory.g3 import ExperimentProtocol, PairedArm
from rsi_eda.memory.history import Pointer, pointer_bytes, read_history, read_pointer
from rsi_eda.memory.learn import Claim, LearnBinding, ProposerDecision, SealedTask, propose
from rsi_eda.memory.objects import ObjectIdentity, safe_path
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.revision import FactRegistry, Observation
from rsi_eda.memory.settlement import ReplayContext, SettlementProposal, replay_settlement, settle_one
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import Revision, revision_to_bytes, revision_to_json
from rsi_eda.memory.settlement import SettlementPolicy


@dataclass(frozen=True)
class Experiment:
    plan: PairPlan
    admission: PairAdmission
    evidence: ArmEvidence
    refs: tuple[str, ...]


def fork_controlled(prefix: Prefix, root: Path, registry: FactRegistry) -> ObjectStore:
    """Copy the pinned W99 history, never its live pointer or writer state."""
    if (prefix.ref.name != "controlled-prefix.json"
            or prefix != restore_prefix(prefix.ref, prefix.digest)):
        raise ValueError("controlled prefix required")
    source = ObjectStore(Path(prefix.state["memory"]))
    if root.resolve().is_relative_to(source.root.resolve()):
        raise ValueError("private destination required")
    snapshot = SnapshotRef(**prefix.state["snapshot"])
    pointer = Pointer(1, prefix.state["commit"], snapshot.snapshot_id, snapshot.sha256)
    history = read_history(source, pointer)
    root.mkdir(mode=0o700)
    store = ObjectStore(root)
    for item in history.commits:
        key = item.commit_id
        store.store(ObjectIdentity("commit", key), source.read_path(f"commits/{key}.json"))
        ref = SnapshotRef(item.snapshot_id, item.snapshot_sha256)
        snap = verify_snapshot(source, ref, registry)
        store.store(ObjectIdentity("snapshot", item.snapshot_id), source.read_path(snap.path, snap.sha256))
        for entry in snap.entries:
            store.store(ObjectIdentity("experience", entry.experience_id, entry.revision),
                        source.read_path(entry.path, entry.sha256))
    (root / "current.json").write_bytes(pointer_bytes(pointer))
    (root / "controlled-drs").write_bytes(canonical_bytes((prefix.digest, pointer.commit_id, pointer.sha256)))
    return store


def _approved(exp: Experiment, policy: SettlementPolicy) -> tuple[str, ...]:
    refs = tuple(sorted(set(exp.refs)))
    review = resolve_evidence(refs, policy.archive, policy.permits)
    if len(refs) != 2 or not review.publishable or review.problems:
        raise ValueError("missing approved development records")
    plan = exp.plan
    d = plan.design
    expected = {(s.report.gds.sha256, e.report.gds.sha256, e.report.report_sha256):
                "succeeded" if e.verdict.advance else "failed"
                for s, e in zip(exp.admission.starts, exp.evidence.ends, strict=True)}
    for ref in refs:
        r = policy.archive.load_record(ref)
        if (not r or not r.report or r.origin != "drs" or r.task_id != d.pair_id
                or r.run_id != plan.identity or r.revision != exp.admission.revision or r.attempt_id != 0
                or r.rule_bundle != d.bundle or r.action != "translate_x" or r.unit != "dbu"
                or r.interval != (d.interval.lo, d.interval.hi) or r.hard_status != "PASSED"
                or expected.pop((r.input.sha256, r.candidate.sha256, r.report.sha256), None) != r.outcome):
            raise ValueError("mismatched approved record")
    return refs


@dataclass(frozen=True)
class _Handoff:
    task: SealedTask
    update: SettlementProposal
    protocol: ExperimentProtocol
    relative: str
    raw: bytes


def _prepare(binding: Binding, experiment: Experiment, store: ObjectStore,
             policy: SettlementPolicy, revision: Revision) -> _Handoff:
    """Reconstruct the exact, controlled submission without writing or publishing."""
    plan, admission, evidence = experiment.plan, experiment.admission, experiment.evidence
    selection, d = plan.selection, plan.design
    marker = store.root / "controlled-drs"
    if (not marker.is_file() or marker.is_symlink() or marker.read_bytes() != canonical_bytes(
            (selection.prefix_digest, selection.commit, selection.snapshot))):
        raise ValueError("private controlled fork required")
    claim = selection.claim
    result = judge_pair(plan, admission, evidence)
    if (claim is None or not admit_learning(claim.source, "selection", policy.permits).admitted
            or result.status != "REFUTED" or result.reasons != ("T:new_via",)
            or result.g2 != ("ADVANCE", "REJECTED")):
        raise ValueError("not a controlled VIA counterexample")
    if (binding.status != "LOADED" or binding.mode != "repair" or binding.commit_id != selection.commit
            or binding.snapshot_sha256 != selection.snapshot or not binding.snapshot_id
            or bind(BindingRequest("repair", policy.registry), store, binding) != binding):
        raise ValueError("incorrect opening snapshot")
    old = next((r for r in binding.entries if r.experience_id == claim.experience), None)
    refs = _approved(experiment, policy)
    scope = (Observation("margin", "gte", d.scope.lo, "dbu"), Observation("margin", "lte", d.scope.hi, "dbu"))
    narrowed = (replace(scope[0], value=d.margins[0]), scope[1])
    if (not old or old.status != "recommended" or revision.status != old.status
            or old.match.topology != "via" or old.match.physical_relation != "spacing"
            or old.revision != claim.revision or old.guidance.claim != claim.proposition
            or old.match.rule_bundle != d.bundle or old.match.required_observations != scope
            or revision.match != replace(old.match, required_observations=narrowed)
            or revision.guidance != old.guidance or revision.experience_id != claim.experience
            or revision.previous_revision != claim.revision or revision.evidence_refs != refs):
        raise ValueError("not the registered narrowing")
    key = canonical_digest((claim.experience, claim.revision, scope, sorted(result.reports)))
    arms = tuple(PairedArm("control" if arm.side == "C" else "experimental", arm.baseline,
                           f"translate_x:{d.role}:{d.delta}", "margin", d.fixed,
                           end.report.report_sha256, end.verdict.decision, new_via=arm.side == "T")
                 for arm, end in zip(admission.scenes.arms, evidence.ends, strict=True))
    span = f"margin [{d.scope.lo},{d.scope.hi}] DBU"
    protocol = ExperimentProtocol(key, claim.proposition, True, True, True, span, "margin", d.fixed, arms)
    task = SealedTask(d.pair_id, plan.identity, admission.revision, "drs", "development", True,
                      "refuted", (key, selection.snapshot, *result.reports), (arms[0].action,),
                      refs, span, ("no generalization",), ("SPACE", "VIA"))
    # The immutable L99 request includes Learn's view_id but omits SealedTask.inputs.
    # Commit to the original snapshot, all four reports and their approval context.
    locks = tuple(end.verification.lock_digest for end in evidence.ends)
    view_id = canonical_digest((selection.snapshot, plan, task, protocol, result, admission.token,
                                policy.permits, locks))
    view = LearnBinding(task.task_id, task.revision, task.origin, task.split, view_id,
                        (old.guidance.claim,))
    decision = ProposerDecision("refine", revision.change_reason, refs,
                                (Claim(claim.proposition, "counterexample", span),))
    proposal = propose(view, task, lambda _: decision, 1)
    relative = f"audit/drs/{key}.json"
    raw = canonical_bytes((plan, task, protocol, result, admission.token, policy.permits,
                           locks, proposal, revision))
    return _Handoff(task, SettlementProposal(proposal, revision), protocol, relative, raw)


def settle_experiment(binding: Binding, experiment: Experiment, store: ObjectStore,
                      policy: SettlementPolicy, revision: Revision) -> Settlement:
    handoff = _prepare(binding, experiment, store, policy, revision)
    safe_path(store.root, handoff.relative).parent.mkdir(parents=True, exist_ok=True)
    path = safe_path(store.root, handoff.relative)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(handoff.raw)
    if path.is_symlink() or path.read_bytes() != handoff.raw:
        raise ValueError("changed experiment")
    return settle_one(binding, handoff.task, handoff.update, store,
                      replace(policy, protocol=handoff.protocol))


def next_binding(receipt: Settlement, store: ObjectStore, policy: SettlementPolicy,
                 experiment: Experiment) -> Binding | None:
    if receipt.status != "PUBLISHED" or not receipt.commit_id or not receipt.snapshot_id:
        return None
    try:
        return _released(receipt, store, policy, experiment)
    except (ValueError, OSError, LookupError, TypeError):
        # Missing, malformed or replaced artifacts cannot unlock a dependent pair.
        return None


def _released(receipt: Settlement, store: ObjectStore, policy: SettlementPolicy,
              experiment: Experiment) -> Binding | None:
    chain = read_history(store, read_pointer(store))
    head = chain.head
    pick = experiment.plan.selection
    claim = pick.claim
    # On replay L99 reports the retry head. Its original base remains in the audit.
    attempt_base = head.commit_id if receipt.replayed else pick.commit
    if (claim is None or head.commit_id != receipt.commit_id or head.operation != "publish"
            or head.snapshot_id != receipt.snapshot_id or head.event_id != receipt.event_id
            or head.request_digest != receipt.request_digest or receipt.base_commit != attempt_base):
        return None
    base = next((c for c in chain.commits if c.commit_id == pick.commit), None)
    if base is None or base.snapshot_sha256 != pick.snapshot:
        return None
    opening = bind(BindingRequest("repair", policy.registry, expected_commit=base.commit_id,
                                  snapshot_ref=SnapshotRef(base.snapshot_id, pick.snapshot)), store, None)
    result = bind(BindingRequest("repair", policy.registry, expected_commit=head.commit_id,
                                 snapshot_ref=SnapshotRef(head.snapshot_id, head.snapshot_sha256)), store, None)
    revision = next((r for r in result.entries if r.experience_id == claim.experience), None)
    if (result.status != "LOADED" or revision is None
            or sha256(revision_to_bytes(revision)).hexdigest() != receipt.candidate_digest):
        return None
    handoff = _prepare(opening, experiment, store, policy, revision)
    if store.read_path(handoff.relative) != handoff.raw:
        return None
    context = ReplayContext(policy.archive, policy.permits, policy.registry, handoff.protocol)
    if not replay_settlement(store, head.event_id, context).ok:
        return None
    record = json.loads(store.read_path(f"audit/settlements/{head.event_id}.json"))
    # L99 can faithfully replay a rejection. Require an exact approved submission.
    proposal = json.loads(canonical_bytes(handoff.update.proposal))
    del proposal["publish_request"]  # L99 omits this transient field.
    if (record["g3"]["outcome"] != "publish" or record["g3"]["publishable"] is not True
            or canonical_bytes(record["proposal"]) != canonical_bytes(proposal)
            or canonical_bytes(record["revision"]) != canonical_bytes(revision_to_json(revision))):
        return None
    task = record["sealed_task"]
    if (task["origin"] != "drs" or task["run_id"] != handoff.task.run_id
            or task["task_id"] != handoff.task.task_id or task["revision"] != handoff.task.revision
            or tuple(task["evidence"]) != handoff.task.evidence
            or record["request_digest"] != head.request_digest or record["original_base"] != pick.commit
            or record["revision_digest"] != receipt.candidate_digest
            or read_pointer(store) != chain.pointer):
        return None
    return result
