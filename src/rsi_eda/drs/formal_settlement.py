"""Formal Learn/G3 settlement for a refuted pair, reusing main-line memory APIs.

Only a REFUTED formal pair may reach this module.  The proposal is built with
``memory.learn.propose`` and published/audited through ``memory.settlement``
on a private fork of the P memory.  No model, tool or live pointer is touched.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from rsi_eda.drs.formal_model import (
    FormalClaim,
    FormalDesign,
    FormalFreeze,
    FormalManifest,
    FormalPolicy,
    FormalVerdict,
    PairBooking,
    add_authorized,
)
from rsi_eda.drs.formal_runtime import FormalStageResult
from rsi_eda.drs.formal_source import FormalPrefix, claim_digest
from rsi_eda.drs.formal_validation import FormalScope, formal_scope
from rsi_eda.memory.binding import Binding, bind
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.eligibility import SealedSource, admit_learning
from rsi_eda.memory.evidence import EvidenceArchive, resolve_evidence
from rsi_eda.memory.g3 import ExperimentProtocol, PairedArm, review_claims
from rsi_eda.memory.history import Pointer, pointer_bytes, read_history
from rsi_eda.memory.learn import Claim as Lesson
from rsi_eda.memory.learn import LearnBinding, ProposerDecision, SealedTask, propose
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore, safe_path
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.revision import (
    FactRegistry,
    Guidance,
    Match,
    Observation,
    Revision,
)
from rsi_eda.memory.settlement import (
    ReplayContext,
    ReplayReport,
    SettlementPolicy,
    SettlementProposal,
    replay_settlement,
    settle_one,
)
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.wide.prefix import restore_prefix


@dataclass(frozen=True)
class FormalLearn:
    archive: EvidenceArchive
    policy: SettlementPolicy
    refs: tuple[str, ...]
    revision: Revision


@dataclass(frozen=True)
class FormalSettlement:
    receipt: Settlement | None
    pending: str = ""
    published: bool = False
    replay: ReplayReport | None = None
    audit_path: str = ""


def fork_formal(prefix: FormalPrefix, root: Path, registry: FactRegistry) -> ObjectStore:
    """Copy the pinned P memory history, never its live pointer or writer state."""
    if (prefix.ref.name != "prefix.json"
            or prefix.prefix != restore_prefix(prefix.ref, prefix.prefix.digest)):
        raise ValueError("formal P prefix required")
    state = prefix.prefix.state
    source = ObjectStore(Path(str(state["memory"])))
    if root.resolve().is_relative_to(source.root.resolve()):
        raise ValueError("private destination required")
    snapshot = SnapshotRef(**state["snapshot"])
    pointer = Pointer(1, str(state["commit"]), snapshot.snapshot_id, snapshot.sha256)
    history = read_history(source, pointer)
    root.mkdir(mode=0o700)
    store = ObjectStore(root)
    for item in history.commits:
        key = item.commit_id
        store.store(ObjectIdentity("commit", key), source.read_path(f"commits/{key}.json"))
        ref = SnapshotRef(item.snapshot_id, item.snapshot_sha256)
        snap = verify_snapshot(source, ref, registry)
        store.store(ObjectIdentity("snapshot", item.snapshot_id),
                    source.read_path(snap.path, snap.sha256))
        for entry in snap.entries:
            store.store(ObjectIdentity("experience", entry.experience_id, entry.revision),
                        source.read_path(entry.path, entry.sha256))
    (root / "current.json").write_bytes(pointer_bytes(pointer))
    (root / "formal-drs").write_bytes(
        canonical_bytes((prefix.prefix.digest, pointer.commit_id, pointer.sha256)))
    return store


def _scope(variable: str, low: int, high: int, unit: str,
           exclusive_lower: bool = False) -> tuple[Observation, Observation]:
    low_operator = "gt" if exclusive_lower else "gte"
    return (Observation(variable, low_operator, low, unit),
            Observation(variable, "lte", high, unit))


def formal_add_revision(claim: FormalClaim, design: FormalDesign,
                        scope: FormalScope, refs: tuple[str, ...]) -> Revision:
    """Deterministic new experience revision for the registered add path."""
    if not scope.add or claim.opening_revision is not None:
        raise ValueError("add revision requires an add scope")
    if scope.claim != claim.proposition:
        raise ValueError("add scope claim mismatch")
    span_scope = scope.new_observations
    return Revision(
        format_version=1, experience_id=scope.experience_id, revision=1,
        previous_revision=None, status="recommended",
        match=Match(claim.rule_bundle, design.physical_relation,
                    design.topology, span_scope),
        guidance=Guidance(claim.proposition, (design.action,),
                          tuple(design.derived)),
        skill_refs=(), evidence_refs=tuple(sorted(set(refs))),
        change_reason="formal add counterexample")


def _four_reports(stages: tuple[tuple[FormalStageResult, FormalStageResult],
                                tuple[FormalStageResult, FormalStageResult]],
                  verdict: FormalVerdict) -> tuple[str, str, str, str]:
    expected = (stages[0][0].report_digest, stages[1][0].report_digest,
                stages[0][1].report_digest, stages[1][1].report_digest)
    if any(not digest for digest in expected) or verdict.reports != expected:
        raise ValueError("four formal report digests required")
    return (expected[0], expected[1], expected[2], expected[3])


def _approved(claim: FormalClaim, design: FormalDesign, booking: PairBooking,
              plan_identity: str, stages: tuple[tuple[FormalStageResult, FormalStageResult],
                                                tuple[FormalStageResult, FormalStageResult]],
              verdict: FormalVerdict, learn: FormalLearn) -> tuple[str, ...]:
    _four_reports(stages, verdict)
    refs = tuple(sorted(set(learn.refs)))
    if len(refs) != 2 or len(learn.refs) != 2:
        raise ValueError("formal settlement needs two distinct side records")
    review = resolve_evidence(refs, learn.archive, learn.policy.permits)
    if not review.publishable or review.problems:
        raise ValueError("missing approved formal records")
    expected: dict[tuple[str, str, str], str] = {}
    for index, side in enumerate(("C", "T")):
        initial, final = stages[index]
        outcome = "succeeded" if verdict.g2[index] == "ADVANCE" else "failed"
        expected[(initial.gds_sha256, final.gds_sha256, final.report_digest)] = outcome
    for ref in refs:
        record = learn.archive.load_record(ref)
        if (record is None or record.report is None or record.origin != "drs"
                or record.task_id != booking.pair_id or record.run_id != plan_identity
                or record.revision != 0 or record.attempt_id != 0
                or record.rule_bundle != claim.rule_bundle or record.action != claim.action
                or record.unit != design.unit
                or record.interval != (design.scope.lo, design.scope.hi)
                or record.hard_status != "PASSED"
                or expected.pop((record.input.sha256, record.candidate.sha256,
                                 record.report.sha256), None) != record.outcome):
            raise ValueError("mismatched approved formal record")
    return refs


def settle_formal(prefix: FormalPrefix, claim: FormalClaim, design: FormalDesign,
                  booking: PairBooking, plan_identity: str, verdict: FormalVerdict,
                  stages: tuple[tuple[FormalStageResult, FormalStageResult],
                                tuple[FormalStageResult, FormalStageResult]],
                  learn: FormalLearn, output: Path, freeze: FormalFreeze,
                  manifest: FormalManifest, *,
                  policy: FormalPolicy | None = None) -> FormalSettlement:
    """Publish only a REFUTED pair on the registered free of scope changes."""
    if verdict.status != "REFUTED":
        return FormalSettlement(None, "only a refuted pair may reach Learn/G3")
    design.validate()
    claim.validate_static()
    freeze.validate()
    manifest.verify()
    if claim.claim_id != booking.claim_id or design.pair_id != booking.pair_id:
        raise ValueError("claim or design differs from booking")
    if claim.prefix != prefix.binding():
        raise ValueError("claim prefix binding mismatch")
    if (freeze.prefix_digest != claim.prefix.digest
            or freeze.index_sha != claim.prefix.index_sha
            or freeze.commit != claim.prefix.commit
            or freeze.snapshot != claim.prefix.snapshot):
        raise ValueError("freeze differs from claim prefix")
    if (freeze.authorization != claim.authorization
            or manifest.authorization != freeze.authorization
            or manifest.digest != freeze.manifest_digest
            or manifest.prefix_digest != freeze.prefix_digest
            or manifest.index_sha != freeze.index_sha):
        raise ValueError("authorization or manifest differs from freeze")
    if not claim.source.sealed:
        raise ValueError("claim source is not sealed")
    if (claim.metric != design.metric or claim.action != design.action
            or claim.expected != design.expected
            or claim.rule_bundle != design.rule_bundle
            or not (claim.scope.lo <= design.scope.lo <= design.scope.hi <= claim.scope.hi)):
        raise ValueError("claim and design are not aligned")
    if any(permit not in freeze.permits for permit in claim.permits):
        raise ValueError("claim permit not in approved permits")
    decision = admit_learning(
        SealedSource(claim.source.seal_id, claim.origin, claim.source.split,
                     claim.source.sealed),
        "learn", freeze.permits)
    if not decision.admitted:
        return FormalSettlement(None, "learn source not permitted: " + decision.reason)
    effective_policy = policy if policy is not None else FormalPolicy()
    effective_policy.validate()
    is_add = claim.opening_revision is None
    if is_add:
        if claim.experience_id is not None:
            raise ValueError("add claim must not name an old experience")
        if not (effective_policy.allow_add and add_authorized(claim.authorization)):
            return FormalSettlement(
                None, "add path requires policy allow_add and add authorization")
        scope = formal_scope(claim, design)
    else:
        if claim.experience_id is None:
            raise ValueError("formal settlement requires an experience id")
        scope = formal_scope(claim, design)
    if learn.archive.root != learn.policy.archive.root:
        raise ValueError("formal learn archive differs from settlement policy")
    for index in (0, 1):
        initial, final = stages[index]
        if (initial.side != ("C", "T")[index]
                or final.side != ("C", "T")[index]
                or initial.status != "ADMITTED"
                or final.status != "REPORTED"):
            raise ValueError("formal settlement requires admitted and reported stages")
        if final.hard_status != "PASSED":
            raise ValueError("formal settlement requires passed final hard checks")
    refs = _approved(claim, design, booking, plan_identity, stages, verdict, learn)
    unit = design.unit
    claim_scope = _scope(design.variable, claim.scope.lo, claim.scope.hi, unit)
    narrowed = _scope(design.variable, design.scope.lo, design.scope.hi, unit,
                      design.exclusive_lower)
    if claim_scope != scope.old_observations or narrowed != scope.new_observations:
        raise ValueError("formal scope observations differ from design")
    base = canonical_digest((booking.base_commit, booking.base_snapshot, booking.block))
    arms = []
    arm_names: tuple[Literal["control", "experimental"],
                     Literal["control", "experimental"]] = ("control", "experimental")
    for index, arm_name in enumerate(arm_names):
        initial, final = stages[index]
        new_locations = tuple(final.new_locations) if arm_name == "experimental" else ()
        if not new_locations and arm_name == "experimental":
            new_locations = tuple(sorted(
                text for text in final.markers if text not in set(initial.markers)))
        arms.append(PairedArm(
            arm_name, base, claim.action, design.variable, design.fixed,
            final.report_digest, verdict.g2[index],
            new_locations=new_locations,
            new_via=bool(arm_name == "experimental" and final.new_via)))
    span = f"{design.variable} [{design.scope.lo},{design.scope.hi}] {design.unit}"
    protocol = ExperimentProtocol(
        canonical_digest((claim.claim_id, design.pair_id, claim.proposition,
                          verdict.reports)),
        claim.proposition, True, bool(freeze.authorization.strip()), True, span,
        design.variable, design.fixed, tuple(arms))
    task = SealedTask(
        booking.pair_id, plan_identity, 0, "drs", "development", True, "refuted",
        (claim_digest(claim), booking.base_snapshot, *verdict.reports),
        (claim.action,), refs, span, ("no generalization",),
        (claim.rule_bundle, design.unit))
    store_root = output / "memory"
    if store_root.exists():
        raise ValueError("settlement output already exists")
    store = fork_formal(prefix, store_root, learn.policy.registry)
    opening = bind(prefix.prefix.binding(learn.policy.registry), store, None)
    state = prefix.prefix.state
    if (opening.status != "LOADED" or opening.mode != "repair"
            or opening.commit_id != state["commit"]
            or opening.snapshot_sha256 != state["snapshot"]["sha256"]):
        raise ValueError("incorrect formal opening snapshot")
    if is_add:
        if opening.entries:
            raise ValueError("add path requires empty opening memory")
        old = None
        expected_revision = formal_add_revision(claim, design, scope, refs)
        revision = learn.revision
        if revision != expected_revision:
            raise ValueError("not the registered formal add revision")
    else:
        old = next((r for r in opening.entries
                    if r.experience_id == claim.experience_id), None)
        if (old is None or old.status != "recommended"
                or old.revision != claim.opening_revision
                or old.guidance.claim != claim.proposition
                or old.match.rule_bundle != claim.rule_bundle
                or old.match.required_observations != claim_scope):
            raise ValueError("opening experience or scope mismatch")
        revision = learn.revision
        if (revision.experience_id != old.experience_id
                or revision.previous_revision != old.revision
                or revision.revision != old.revision + 1
                or revision.status != old.status
                or revision.guidance != old.guidance
                or revision.match != replace(old.match,
                                             required_observations=narrowed)
                or revision.skill_refs != old.skill_refs
                or revision.evidence_refs != refs
                or not revision.change_reason.strip()):
            raise ValueError("not the registered formal narrowing")
    view_id = canonical_digest((booking.base_snapshot, claim.claim_id, design.pair_id,
                                task, protocol, verdict, list(verdict.reports),
                                list(claim.permits)))
    view_claim = claim.proposition if old is None else old.guidance.claim
    view = LearnBinding(task.task_id, task.revision, task.origin, task.split, view_id,
                        (view_claim,))
    lesson = Lesson(claim.proposition, "counterexample", span)
    operation: Literal["add", "refine"] = "add" if is_add else "refine"
    proposal_decision = ProposerDecision(operation, revision.change_reason, refs,
                                         (lesson,))
    proposal = propose(view, task, lambda _: proposal_decision, 1)
    review = resolve_evidence(refs, learn.archive, learn.policy.permits)
    g3_decision = review_claims(proposal, review, protocol)
    if (not proposal.admitted or g3_decision.outcome != "publish"
            or not g3_decision.publishable):
        detail = "; ".join(g3_decision.reasons) or g3_decision.outcome
        raise ValueError(f"formal G3 rejected: {detail}")
    key = canonical_digest((claim.claim_id, design.pair_id, claim_digest(claim),
                            verdict.status, list(refs)))
    relative = f"audit/formal-drs/{key}.json"
    safe_path(store.root, relative).parent.mkdir(parents=True, exist_ok=True)
    path = safe_path(store.root, relative)
    raw = canonical_bytes((claim, design, task, protocol, verdict, refs, proposal,
                           revision))
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    if path.is_symlink() or path.read_bytes() != raw:
        raise ValueError("changed formal experiment")
    receipt = settle_one(opening, task, SettlementProposal(proposal, revision), store,
                         replace(learn.policy, protocol=protocol))
    if receipt.status != "PUBLISHED":
        return FormalSettlement(receipt, f"publication not released: {receipt.status}")
    report = None
    try:
        context = ReplayContext(learn.policy.archive, learn.policy.permits,
                                learn.policy.registry, protocol)
        report = replay_settlement(store, receipt.event_id, context)
    except (ValueError, OSError, LookupError, TypeError) as exc:
        return FormalSettlement(receipt, f"settlement replay error: {exc}")
    if report is None or not report.ok:
        detail = "missing" if report is None else (report.first_mismatch or "mismatch")
        return FormalSettlement(receipt, f"settlement replay not ok: {detail}", False,
                                report)
    return FormalSettlement(receipt, "", True, report, relative)
