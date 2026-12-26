"""Hand off controlled, sealed counterexamples to Learn and L99 in a private fork."""
import json
from dataclasses import dataclass, replace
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
from rsi_eda.memory.settlement import SettlementProposal, settle_one
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import Revision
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


def settle_experiment(binding: Binding, experiment: Experiment, store: ObjectStore,
                      policy: SettlementPolicy, revision: Revision) -> Settlement:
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
    view = LearnBinding(task.task_id, task.revision, task.origin, task.split, selection.snapshot,
                        (old.guidance.claim,))
    decision = ProposerDecision("refine", revision.change_reason, refs,
                                (Claim(claim.proposition, "counterexample", span),))
    proposal = propose(view, task, lambda _: decision, 1)
    relative = f"audit/drs/{key}.json"
    safe_path(store.root, relative).parent.mkdir(parents=True, exist_ok=True)
    path = safe_path(store.root, relative)
    raw = canonical_bytes((plan, task, protocol, result, admission.token, policy.permits,
                           tuple(end.verification.lock_digest for end in evidence.ends),
                           proposal, revision))
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    if path.is_symlink() or path.read_bytes() != raw:
        raise ValueError("changed experiment")
    return settle_one(binding, task, SettlementProposal(proposal, revision), store,
                      replace(policy, protocol=protocol))


def next_binding(receipt: Settlement, store: ObjectStore, policy: SettlementPolicy,
                 experiment: Experiment) -> Binding | None:
    if receipt.status != "PUBLISHED" or not receipt.commit_id or not receipt.snapshot_id:
        return None
    head = read_history(store, read_pointer(store)).head
    if (head.commit_id != receipt.commit_id or head.operation != "publish"
            or head.snapshot_id != receipt.snapshot_id or head.event_id != receipt.event_id
            or head.request_digest != receipt.request_digest):
        return None
    plan = experiment.plan
    pick = plan.selection
    marker = safe_path(store.root, "controlled-drs")
    if (not marker.is_file() or marker.read_bytes() != canonical_bytes(
            (pick.prefix_digest, pick.commit, pick.snapshot)) or receipt.base_commit != pick.commit):
        return None
    audit = safe_path(store.root, f"audit/settlements/{head.event_id}.json")
    if not audit.is_file():
        return None
    record = json.loads(audit.read_bytes())
    task = record["sealed_task"]
    if (task["origin"] != "drs" or task["run_id"] != plan.identity
            or task["task_id"] != plan.design.pair_id or task["revision"] != experiment.admission.revision
            or set(task["evidence"]) != set(experiment.refs)
            or record["request_digest"] != head.request_digest or record["original_base"] != pick.commit
            or record["revision_digest"] != receipt.candidate_digest
            or judge_pair(plan, experiment.admission, experiment.evidence).status != "REFUTED"):
        return None
    request = BindingRequest("repair", policy.registry, expected_commit=head.commit_id,
                             snapshot_ref=SnapshotRef(head.snapshot_id, head.snapshot_sha256))
    result = bind(request, store, None)
    return result if result.status == "LOADED" else None
