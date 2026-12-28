"""Independent formal revalidation: real retrieval scope, isolation, pins, rescore."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from rsi_eda.drs.formal_model import FormalClaim, FormalDesign, is_digest
from rsi_eda.drs.validation import (
    independence_problem,
    observations_complete,
    retrieval_scope,
)
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import LearningPermit, SealedSource, admit_learning
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import FactRegistry, Observation, Revision
from rsi_eda.memory.snapshot import SnapshotRef


@dataclass(frozen=True)
class IndependentCase:
    """One offline independent-task record with its registration and observations."""

    name: str
    retain: bool
    old_hit: bool
    new_hit: bool
    new_excluded: bool
    observed: bool
    isolated: bool
    family: str
    registration: str = ""
    required: tuple[str, ...] = ()
    observations: tuple[str, ...] = ()
    evidence: str = ""
    problem: str = ""
    old_miss: bool = False


@dataclass(frozen=True)
class IndependentRow:
    name: str
    keep: bool
    hit: bool
    excluded: bool
    reason: str


@dataclass(frozen=True)
class IndependentCheck:
    rows: tuple[IndependentRow, ...]
    passed: bool
    registration_digest: str = ""
    frozen_digest: str = ""
    published_count: int = 0
    rescore: str = "not_applicable"
    rescore_audit: str = ""
    evidence_digest: str = ""
    scope_digest: str = ""
    query_digest: str = ""
    cases_digest: str = ""
    permits_digest: str = ""
    plan_digest: str = ""


RescoreStatus = Literal["ok", "failed", "conflict", "missing"]


@dataclass(frozen=True)
class RescoreRequest:
    """Frozen sealed inputs handed to an injected independent scorer."""

    rows: tuple[IndependentRow, ...]
    cases: tuple[tuple[str, str], ...]
    old_commit: str
    new_commit: str
    registration_digest: str
    frozen_digest: str
    evidence_digest: str


@dataclass(frozen=True)
class RescoreResult:
    status: RescoreStatus
    score: str = ""
    audit_digest: str = ""
    reason: str = ""


class Rescorer(Protocol):
    """Optional independent scorer; real scoring is injected by an approved stage."""

    def score(self, request: RescoreRequest) -> RescoreResult: ...


def _checked_rescore(result: object) -> RescoreResult:
    if not isinstance(result, RescoreResult):
        return RescoreResult(
            "failed", reason=f"invalid rescore result: {type(result).__name__}")
    if (not isinstance(result.status, str)
            or result.status not in ("ok", "failed", "conflict", "missing")):
        return RescoreResult(
            "failed", reason=f"invalid rescore result: status {result.status!r}")
    if not isinstance(result.score, str):
        return RescoreResult("failed", reason="invalid rescore result: score type")
    if not isinstance(result.audit_digest, str):
        return RescoreResult("failed",
                             reason="invalid rescore result: audit digest type")
    if not isinstance(result.reason, str):
        return RescoreResult("failed", reason="invalid rescore result: reason type")
    if result.status == "ok":
        if not result.score.strip():
            return RescoreResult(
                "failed", score=result.score, audit_digest=result.audit_digest,
                reason="invalid rescore result: empty score")
        if not is_digest(result.audit_digest):
            return RescoreResult(
                "failed", score=result.score, audit_digest=result.audit_digest,
                reason="invalid rescore result: audit digest")
    return result


def rescore_adapter(rescorer: Rescorer,
                    request: RescoreRequest
                    ) -> Callable[[tuple[IndependentRow, ...]], RescoreResult]:
    """Wrap one injected scorer; only a validated RescoreResult is accepted."""
    if not isinstance(request, RescoreRequest):
        raise ValueError("invalid rescore request")

    def call(rows: tuple[IndependentRow, ...]) -> RescoreResult:
        try:
            result = rescorer.score(replace(request, rows=rows))
        except Exception as exc:
            return RescoreResult("failed", reason=f"{type(exc).__name__}: {exc}")
        return _checked_rescore(result)

    return call


def check_independent(
    cases: tuple[IndependentCase, ...], *,
    registration_digest: str, frozen_digest: str,
    published: tuple[str, ...],
    touched_families: tuple[str, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult]
    | None = None,
    evidence_digest: str = "",
    require_evidence: bool = False,
) -> IndependentCheck:
    """Revalidate independent tasks without touching any tool or archive.

    The live registration digest must equal the externally frozen expected
    digest; publication events must be unique (at most one publication); every
    case must carry its own matching registration and evidence digest, a
    non-empty untouched family, complete observations and the registered
    hit/exclusion pattern.  A failing optional rescore callable or scorer is
    recorded as an error, never raised.  A plain string rescore callable is
    accepted only as a legacy direct-callable compatibility path; injected
    Rescorer objects go through ``rescore_adapter`` and must return a valid
    RescoreResult.
    """
    binder = ""
    if not registration_digest or not frozen_digest or registration_digest != frozen_digest:
        binder = "registration digest changed"
    evidence_problem = ""
    if require_evidence and not evidence_digest.strip():
        evidence_problem = "missing frozen evidence digest"
    publication = ""
    if published and (len(set(published)) != len(published) or len(published) > 1):
        publication = "duplicate publication"
    seen: set[str] = set()
    rows: list[IndependentRow] = []
    for case in cases:
        reason = ""
        if not isinstance(case.name, str) or not case.name.strip() or case.name in seen:
            reason = "duplicate or empty case name"
        elif not isinstance(case.problem, str):
            reason = "invalid independent case"
        elif case.problem:
            reason = case.problem
        elif publication:
            reason = publication
        elif binder:
            reason = binder
        elif not isinstance(case.family, str) or not case.family.strip():
            reason = "missing family"
        elif not case.isolated or case.family in touched_families:
            reason = "not independent"
        elif not case.registration or case.registration != frozen_digest:
            reason = "case registration mismatch"
        elif evidence_problem:
            reason = evidence_problem
        elif evidence_digest and (not case.evidence
                                  or case.evidence != evidence_digest):
            reason = "case evidence mismatch"
        elif not case.observed:
            reason = "observations incomplete"
        elif (case.required
              and not observations_complete(case.required, case.observations)):
            reason = "observations incomplete"
        elif case.old_miss:
            if case.old_hit:
                reason = "scope not reproduced"
            elif case.retain:
                if not (case.new_hit and not case.new_excluded):
                    reason = "scope not reproduced"
            elif not (case.new_excluded and not case.new_hit):
                reason = "scope not reproduced"
        elif case.retain:
            if not (case.old_hit and case.new_hit and not case.new_excluded):
                reason = "scope not reproduced"
        elif not (case.old_hit and case.new_excluded and not case.new_hit):
            reason = "scope not reproduced"
        seen.add(str(case.name))
        hit = case.new_hit if case.retain else case.new_excluded
        rows.append(IndependentRow(case.name, case.retain, hit,
                                   case.new_excluded and not case.retain, reason))
    frozen_rows = tuple(rows)
    score = "not_applicable"
    audit = ""
    rescore_error = False
    if rescore is not None:
        try:
            value = rescore(frozen_rows)
        except Exception as exc:  # fail closed and keep sealing possible
            score = f"error: {type(exc).__name__}: {exc}"
            rescore_error = True
        else:
            if isinstance(value, str):
                score = value
            else:
                checked = _checked_rescore(value)
                detail = checked.reason or checked.score or "no detail"
                if checked.status == "ok":
                    score = checked.score
                    audit = checked.audit_digest
                elif checked.status in ("failed", "conflict", "missing"):
                    score = f"error: rescore {checked.status}: {detail}"
                    audit = checked.audit_digest
                    rescore_error = True
                else:
                    score = f"error: invalid rescore status: {checked.status!r}"
                    rescore_error = True
    passed = (bool(frozen_rows) and {row.keep for row in frozen_rows} == {True, False}
              and not any(row.reason for row in frozen_rows)
              and not publication and not binder and not evidence_problem
              and not rescore_error)
    return IndependentCheck(frozen_rows, passed, registration_digest, frozen_digest,
                            len(published), score, audit)


@dataclass(frozen=True)
class FormalSnapshotPin:
    """Frozen memory snapshot pin for old/new read-only retrieval bindings."""

    store_root: Path
    commit_id: str
    snapshot_id: str
    snapshot_sha256: str
    registry: FactRegistry
    mode: Literal["repair", "acceptance", "evaluation"] = "repair"
    view_id: str | None = None
    view_sha256: str | None = None
    retrieval_strategy: str = "rank-v1"


@dataclass(frozen=True)
class FormalRetrievalQuery:
    old: FormalSnapshotPin
    new: FormalSnapshotPin


class FormalRetrieval(Protocol):
    """Injected snapshot binding interface used for real independent views."""

    def bind(self, query: FormalRetrievalQuery) -> tuple[Binding, Binding]: ...


def pin_problem(pin: object) -> str:
    """Validate one frozen snapshot pin structure and view/mode pairing."""
    if not isinstance(pin, FormalSnapshotPin):
        return "invalid snapshot pin"
    if not isinstance(pin.store_root, Path) or not pin.store_root.is_absolute():
        return "snapshot store root must be absolute"
    if not isinstance(pin.registry, FactRegistry):
        return "invalid snapshot pin registry"
    if pin.mode not in ("repair", "acceptance", "evaluation"):
        return "invalid snapshot pin mode"
    if not isinstance(pin.commit_id, str) or not pin.commit_id.strip():
        return "missing snapshot commit pin"
    if not isinstance(pin.snapshot_id, str) or not pin.snapshot_id.strip():
        return "missing snapshot id pin"
    if not is_digest(pin.snapshot_sha256):
        return "invalid snapshot digest pin"
    if (not isinstance(pin.retrieval_strategy, str)
            or not pin.retrieval_strategy.strip()):
        return "invalid retrieval strategy"
    if pin.mode == "repair":
        if pin.view_id is not None or pin.view_sha256 is not None:
            return "repair snapshot pin must not carry a view"
    else:
        if (not isinstance(pin.view_id, str) or not pin.view_id.strip()
                or not is_digest(pin.view_sha256)):
            return "acceptance/evaluation snapshot pin needs view pins"
    return ""


def _bind_pin(pin: FormalSnapshotPin, label: str) -> Binding:
    problem = pin_problem(pin)
    if problem:
        raise ValueError(f"{label} {problem}")
    root = Path(pin.store_root)
    request = BindingRequest(
        mode=pin.mode, registry=pin.registry,
        retrieval_strategy=pin.retrieval_strategy,
        snapshot_ref=SnapshotRef(pin.snapshot_id, pin.snapshot_sha256),
        expected_commit=pin.commit_id, view_id=pin.view_id,
        view_sha256=pin.view_sha256)
    try:
        return bind(request, ObjectStore(root), None)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{label} binding failed: {exc}") from exc


class MemoryFormalRetrieval:
    """Real memory-backed retrieval binding over frozen snapshots (no tools)."""

    def bind(self, query: FormalRetrievalQuery) -> tuple[Binding, Binding]:
        if not isinstance(query, FormalRetrievalQuery):
            raise ValueError("invalid retrieval query")
        return _bind_pin(query.old, "old"), _bind_pin(query.new, "new")


class FixedFormalRetrieval:
    """Offline fake retrieval returning preloaded old/new bindings."""

    def __init__(self, old: Binding, new: Binding) -> None:
        if not isinstance(old, Binding) or not isinstance(new, Binding):
            raise ValueError("invalid fixed bindings")
        self.old = old
        self.new = new
        self.queries: list[FormalRetrievalQuery] = []

    def bind(self, query: FormalRetrievalQuery) -> tuple[Binding, Binding]:
        if not isinstance(query, FormalRetrievalQuery):
            raise ValueError("invalid retrieval query")
        self.queries.append(query)
        return self.old, self.new


@dataclass(frozen=True)
class FormalScope:
    """Frozen experience/revision/observation scope for independent queries."""

    experience_id: str
    old_revision: int
    new_revision: int
    claim: str
    old_observations: tuple[Observation, ...]
    new_observations: tuple[Observation, ...]
    add: bool = False


def add_experience_id(claim: FormalClaim, design: FormalDesign) -> str:
    """Deterministic new experience id for the registered add path."""
    number = int(canonical_digest({
        "claim_id": claim.claim_id, "proposition": claim.proposition,
        "metric": claim.metric, "action": claim.action,
        "rule_bundle": claim.rule_bundle, "variable": design.variable,
        "scope": [claim.scope.lo, claim.scope.hi],
    })[:8], 16) % 1_000_000
    return f"exp-{number:06d}"


def formal_scope_problem(scope: object) -> str:
    """Check frozen scope structure and old/new observation narrowing."""
    if not isinstance(scope, FormalScope):
        return "invalid formal scope"
    if not isinstance(scope.experience_id, str) or not scope.experience_id.strip():
        return "invalid scope experience"
    if not isinstance(scope.claim, str) or not scope.claim.strip():
        return "invalid scope claim"
    if not isinstance(scope.add, bool):
        return "invalid scope add flag"
    if scope.add:
        if scope.old_revision != 0 or scope.new_revision != 1:
            return "add scope must create revision 1"
    elif type(scope.old_revision) is not int or scope.old_revision < 1:
        return "invalid scope old revision"
    elif (type(scope.new_revision) is not int
          or scope.new_revision != scope.old_revision + 1):
        return "scope revisions must be adjacent"
    groups = (scope.old_observations, scope.new_observations)
    if any(not isinstance(group, tuple) or len(group) != 2 for group in groups):
        return "scope needs gte/lte observations"
    for index, group in enumerate(groups):
        if any(not isinstance(item, Observation) for item in group):
            return "invalid scope observation"
        low, high = group[0], group[1]
        allowed_low = ("gte", "gt") if index == 1 else ("gte",)
        if (low.operator not in allowed_low or high.operator != "lte"
                or not isinstance(low.fact, str) or not low.fact.strip()
                or low.fact != high.fact
                or not isinstance(low.unit, str) or not low.unit.strip()
                or low.unit != high.unit
                or type(low.value) is not int or type(high.value) is not int
                or low.value > high.value):
            return "invalid scope observation bounds"
    old_low, old_high = scope.old_observations
    new_low, new_high = scope.new_observations
    if new_low.fact != old_low.fact or new_low.unit != old_low.unit:
        return "scope variable/unit mismatch"
    if new_low.value < old_low.value or new_high.value > old_high.value:
        return "scope is not a narrowing"
    return ""


def formal_scope(claim: FormalClaim, design: FormalDesign) -> FormalScope:
    """Derive the frozen old/new revision scope from a registered formal pair.

    Add claims (no opening revision/experience) have no old experience: their
    scope records revision 0 -> 1, the deterministic new experience id, the
    claim scope as old bounds and the design scope as the new bounds.
    """
    design.validate()
    claim.validate_static()
    if (claim.metric != design.metric or claim.action != design.action
            or claim.expected != design.expected
            or claim.rule_bundle != design.rule_bundle
            or not (claim.scope.lo <= design.scope.lo <= design.scope.hi
                    <= claim.scope.hi)):
        raise ValueError("claim and design are not aligned")
    if claim.opening_revision is None:
        if claim.experience_id is not None:
            raise ValueError("add claim must not name an old experience")
        experience_id = add_experience_id(claim, design)
        old_revision, new_revision, add = 0, 1, True
    else:
        if claim.experience_id is None:
            raise ValueError("formal scope requires an experience id")
        experience_id = claim.experience_id
        old_revision = claim.opening_revision
        new_revision = claim.opening_revision + 1
        add = False
    old = (Observation(design.variable, "gte", claim.scope.lo, design.unit),
           Observation(design.variable, "lte", claim.scope.hi, design.unit))
    new_low = "gt" if design.exclusive_lower else "gte"
    new = (Observation(design.variable, new_low, design.scope.lo, design.unit),
           Observation(design.variable, "lte", design.scope.hi, design.unit))
    scope = FormalScope(experience_id, old_revision, new_revision,
                        claim.proposition, old, new, add)
    problem = formal_scope_problem(scope)
    if problem:
        raise ValueError(problem)
    return scope


@dataclass(frozen=True)
class FormalP09Anchor:
    """Trusted anchor binding P09 scope, old P snapshot and frozen evidence."""

    scope: FormalScope
    old_store_root: Path
    old_commit_id: str
    old_snapshot_id: str
    old_snapshot_sha256: str
    frozen_evidence: str


def formal_p09_anchor(claim: FormalClaim, design: FormalDesign, *,
                      old_store_root: Path, old_commit_id: str,
                      old_snapshot_id: str, old_snapshot_sha256: str,
                      frozen_evidence: str) -> FormalP09Anchor:
    """Build the trusted P09 anchor from selected claim/design and P state."""
    if not isinstance(old_store_root, Path) or not old_store_root.is_absolute():
        raise ValueError("P09 old store root must be absolute")
    for value, label in ((old_commit_id, "commit"), (old_snapshot_id, "snapshot"),
                         (old_snapshot_sha256, "snapshot digest")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing P09 {label} pin")
    if not is_digest(old_snapshot_sha256):
        raise ValueError("invalid P09 snapshot digest")
    if not isinstance(frozen_evidence, str) or not is_digest(frozen_evidence):
        raise ValueError("missing externally frozen P09 evidence digest")
    scope = formal_scope(claim, design)
    return FormalP09Anchor(scope, old_store_root.resolve(), old_commit_id,
                           old_snapshot_id, old_snapshot_sha256,
                           frozen_evidence)


@dataclass(frozen=True)
class FormalIndependentCase:
    """One registered independent case queried on old/new memory bindings."""

    name: str
    retain: bool
    family: str
    target: Target
    facts: LocalFacts
    source: SealedSource
    registration: str
    evidence_digest: str
    required_observations: tuple[str, ...] = ()
    observations: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    near_duplicates: tuple[str, ...] = ()
    material_id: str = ""
    artifact_digest: str = ""


@dataclass(frozen=True)
class FormalP09Plan:
    """Frozen P09 independent validation inputs and optional scorer."""

    scope: FormalScope
    query: FormalRetrievalQuery
    retrieval: FormalRetrieval
    cases: tuple[FormalIndependentCase, ...]
    frozen_evidence: str
    touched_identities: tuple[str, ...] = ()
    permits: tuple[LearningPermit, ...] = ()
    rescorer: Rescorer | None = None
    post_publish: bool = False


def _str_tuple(value: object) -> bool:
    return (isinstance(value, tuple)
            and all(isinstance(item, str) and item.strip() for item in value))


def case_problem(case: object) -> str:
    """Validate one independent case structure without TypeError/AttributeError."""
    if not isinstance(case, FormalIndependentCase):
        return "invalid independent case"
    if not isinstance(case.name, str):
        return "invalid independent case name"
    if type(case.retain) is not bool:
        return "invalid independent case retain"
    if not isinstance(case.family, str):
        return "invalid independent case family"
    if not isinstance(case.target, Target):
        return "invalid independent case target"
    if not isinstance(case.facts, LocalFacts):
        return "invalid independent case facts"
    if not isinstance(case.source, SealedSource):
        return "invalid independent case source"
    if not isinstance(case.registration, str):
        return "invalid independent case registration"
    if not isinstance(case.evidence_digest, str):
        return "invalid independent case evidence"
    if not _str_tuple(case.required_observations):
        return "invalid independent case required observations"
    if not _str_tuple(case.observations):
        return "invalid independent case observations"
    if not _str_tuple(case.aliases):
        return "invalid independent case aliases"
    if not _str_tuple(case.near_duplicates):
        return "invalid independent case near duplicates"
    if (not isinstance(case.material_id, str)
            or not isinstance(case.artifact_digest, str)):
        return "invalid independent case identities"
    return ""


def formal_p09_problem(plan: object, anchor: object, *,
                       claim: FormalClaim | None = None,
                       design: FormalDesign | None = None) -> str:
    """Validate plan/anchor binding and all plan/case structures."""
    if not isinstance(plan, FormalP09Plan):
        return "invalid formal P09 plan"
    if not isinstance(anchor, FormalP09Anchor):
        return "missing formal P09 anchor"
    anchor_scope = formal_scope_problem(anchor.scope)
    if anchor_scope:
        return "invalid anchor: " + anchor_scope
    if (not isinstance(anchor.old_store_root, Path)
            or not anchor.old_store_root.is_absolute()):
        return "invalid anchor old store root"
    for value, label in ((anchor.old_commit_id, "commit"),
                         (anchor.old_snapshot_id, "snapshot")):
        if not isinstance(value, str) or not value.strip():
            return f"invalid anchor old {label}"
    if not is_digest(anchor.old_snapshot_sha256):
        return "invalid anchor old snapshot digest"
    if not is_digest(anchor.frozen_evidence):
        return "invalid anchor evidence digest"
    if claim is None or design is None:
        return "claim and design are required"
    try:
        expected_scope = formal_scope(claim, design)
    except Exception as exc:
        return f"invalid formal scope: {type(exc).__name__}: {exc}"
    if anchor.scope != expected_scope:
        return "P09 anchor scope mismatch"
    scope_problem = formal_scope_problem(plan.scope)
    if scope_problem:
        return "invalid P09 scope: " + scope_problem
    if plan.scope != anchor.scope:
        return "P09 scope mismatch"
    if plan.scope != expected_scope:
        return "P09 scope mismatch"
    if not isinstance(plan.query, FormalRetrievalQuery):
        return "invalid P09 query"
    old_pin = pin_problem(plan.query.old)
    if old_pin:
        return "invalid old snapshot pin: " + old_pin
    if plan.post_publish:
        new = plan.query.new
        if not isinstance(new, FormalSnapshotPin):
            return "invalid new snapshot pin: invalid snapshot pin"
        if (not isinstance(new.store_root, Path)
                or not new.store_root.is_absolute()):
            return "invalid new snapshot pin: snapshot store root must be absolute"
        if not isinstance(new.registry, FactRegistry):
            return "invalid new snapshot pin: invalid snapshot pin registry"
        if new.mode not in ("repair", "acceptance", "evaluation"):
            return "invalid new snapshot pin: invalid snapshot pin mode"
        if (not isinstance(new.retrieval_strategy, str)
                or not new.retrieval_strategy.strip()):
            return "invalid new snapshot pin: invalid retrieval strategy"
        if new.mode == "repair":
            if new.view_id is not None or new.view_sha256 is not None:
                return ("invalid new snapshot pin: "
                        "repair snapshot pin must not carry a view")
        elif (not isinstance(new.view_id, str) or not new.view_id.strip()
              or not is_digest(new.view_sha256)):
            return ("invalid new snapshot pin: "
                    "acceptance/evaluation snapshot pin needs view pins")
        if (new.commit_id != "" or new.snapshot_id != ""
                or new.snapshot_sha256 != ""):
            return "post-publish snapshot pin must be a template"
        if new.store_root.resolve() == anchor.old_store_root:
            return "post-publish new store must differ from P store"
        if type(plan.retrieval) is not MemoryFormalRetrieval:
            return "post-publish validation requires memory retrieval"
    else:
        new_pin = pin_problem(plan.query.new)
        if new_pin:
            return "invalid new snapshot pin: " + new_pin
    pin = plan.query.old
    if pin.store_root.resolve() != anchor.old_store_root:
        return "P09 old snapshot store mismatch"
    if (pin.commit_id != anchor.old_commit_id
            or pin.snapshot_id != anchor.old_snapshot_id
            or pin.snapshot_sha256 != anchor.old_snapshot_sha256):
        return "P09 old snapshot mismatch"
    if not isinstance(plan.frozen_evidence, str) or not plan.frozen_evidence:
        return "missing frozen evidence digest"
    if not is_digest(plan.frozen_evidence):
        return "invalid P09 evidence digest"
    if plan.frozen_evidence != anchor.frozen_evidence:
        return "P09 evidence mismatch"
    if not isinstance(plan.cases, tuple):
        return "invalid P09 cases"
    for index, case in enumerate(plan.cases):
        problem = case_problem(case)
        if problem:
            return f"case[{index}]: {problem}"
    if (not isinstance(plan.touched_identities, tuple)
            or any(not isinstance(item, str) or not item.strip()
                   for item in plan.touched_identities)):
        return "invalid P09 touched identities"
    if (not isinstance(plan.permits, tuple)
            or any(not isinstance(item, LearningPermit) for item in plan.permits)):
        return "invalid P09 permits"
    if plan.rescorer is not None and not callable(
            getattr(plan.rescorer, "score", None)):
        return "invalid P09 rescorer"
    if not callable(getattr(plan.retrieval, "bind", None)):
        return "invalid P09 retrieval"
    return ""


def _scope_problem(scope: FormalScope, query: FormalRetrievalQuery,
                   old_binding: Binding, new_binding: Binding) -> str:
    if pin_problem(query.old) or pin_problem(query.new):
        return "scope not reproduced"
    if old_binding.status != "LOADED" or new_binding.status != "LOADED":
        return "scope not reproduced"
    if (old_binding.commit_id != query.old.commit_id
            or old_binding.snapshot_id != query.old.snapshot_id
            or old_binding.snapshot_sha256 != query.old.snapshot_sha256
            or old_binding.mode != query.old.mode
            or old_binding.view_id != query.old.view_id
            or old_binding.view_sha256 != query.old.view_sha256
            or old_binding.retrieval_strategy != query.old.retrieval_strategy
            or new_binding.commit_id != query.new.commit_id
            or new_binding.snapshot_id != query.new.snapshot_id
            or new_binding.snapshot_sha256 != query.new.snapshot_sha256
            or new_binding.mode != query.new.mode
            or new_binding.view_id != query.new.view_id
            or new_binding.view_sha256 != query.new.view_sha256
            or new_binding.retrieval_strategy != query.new.retrieval_strategy
            or not old_binding.commit_id or not new_binding.commit_id
            or old_binding.commit_id == new_binding.commit_id):
        return "scope not reproduced"
    if scope.add:
        if not isinstance(old_binding.entries, tuple) or old_binding.entries:
            return "scope not reproduced"
        revised = next(
            (entry for entry in new_binding.entries
             if entry.experience_id == scope.experience_id
             and entry.revision == scope.new_revision), None)
        if (not isinstance(revised, Revision)
                or revised.status != "recommended"
                or revised.previous_revision is not None
                or revised.revision != 1
                or revised.guidance.claim != scope.claim
                or revised.match.required_observations != scope.new_observations):
            return "scope not reproduced"
        return ""
    previous = next(
        (entry for entry in old_binding.entries
         if entry.experience_id == scope.experience_id
         and entry.revision == scope.old_revision), None)
    revised = next(
        (entry for entry in new_binding.entries
         if entry.experience_id == scope.experience_id
         and entry.revision == scope.new_revision), None)
    if previous is None or revised is None:
        return "scope not reproduced"
    if (not isinstance(previous, Revision) or not isinstance(revised, Revision)
            or previous.status != "recommended"
            or revised.status != "recommended"
            or previous.guidance != revised.guidance
            or previous.guidance.claim != scope.claim
            or revised.previous_revision != scope.old_revision
            or scope.new_revision != scope.old_revision + 1
            or previous.match.required_observations != scope.old_observations
            or revised.match.required_observations != scope.new_observations
            or replace(previous.match,
                       required_observations=revised.match.required_observations)
            != revised.match):
        return "scope not reproduced"
    return ""


def _source_ok(case: FormalIndependentCase, permits: tuple[LearningPermit, ...]) -> bool:
    source = case.source
    if not isinstance(source, SealedSource):
        return False
    if (not source.sealed or source.origin not in ("acceptance", "evaluation")
            or source.split not in ("acceptance", "evaluation")):
        return False
    return not admit_learning(source, "learn", permits).admitted


def _observed_case(case: FormalIndependentCase) -> bool:
    if not observations_complete(case.required_observations, case.observations):
        return False
    for fact in case.required_observations:
        if not isinstance(fact, str) or not fact.strip():
            return False
        if fact == "overlapping_source_count_on_interval":
            continue
        if fact not in case.facts.values:
            return False
    return True


def _case_identities(case: FormalIndependentCase) -> tuple[str, ...]:
    values: list[str] = []
    for value in (case.material_id, case.artifact_digest, *case.near_duplicates,
                  case.target.parent_digest, case.target.report_digest,
                  case.facts.parent_digest, case.facts.report_digest,
                  case.source.seal_id):
        if isinstance(value, str) and value.strip():
            values.append(value)
    return tuple(sorted(set(values)))


def _failed_formal_check(cases: object, reason: str,
                         registration_digest: str, frozen_digest: str,
                         published: tuple[str, ...]) -> IndependentCheck:
    rows: list[IndependentRow] = []
    if isinstance(cases, tuple):
        for case in cases:
            name = (case.name if isinstance(case, FormalIndependentCase)
                    and isinstance(case.name, str) else "")
            keep = (case.retain if isinstance(case, FormalIndependentCase)
                    and type(case.retain) is bool else False)
            rows.append(IndependentRow(name, keep, False, False, reason))
    return IndependentCheck(tuple(rows), False, registration_digest, frozen_digest,
                            len(published), "not_applicable")


def _observation_plain(observation: Observation) -> dict[str, object]:
    return {"fact": observation.fact, "operator": observation.operator,
            "value": observation.value, "unit": observation.unit}


def formal_scope_plain(scope: FormalScope) -> dict[str, object]:
    return {
        "experience_id": scope.experience_id,
        "old_revision": scope.old_revision,
        "new_revision": scope.new_revision,
        "claim": scope.claim,
        "old_observations": [_observation_plain(item)
                             for item in scope.old_observations],
        "new_observations": [_observation_plain(item)
                             for item in scope.new_observations],
        "add": scope.add,
    }


def formal_pin_plain(pin: FormalSnapshotPin) -> dict[str, object]:
    return {
        "store_root": str(pin.store_root),
        "commit_id": pin.commit_id,
        "snapshot_id": pin.snapshot_id,
        "snapshot_sha256": pin.snapshot_sha256,
        "mode": pin.mode,
        "view_id": pin.view_id,
        "view_sha256": pin.view_sha256,
        "retrieval_strategy": pin.retrieval_strategy,
    }


def _case_plain(case: FormalIndependentCase) -> dict[str, object]:
    target, facts, source = case.target, case.facts, case.source
    return {
        "name": case.name,
        "retain": case.retain,
        "family": case.family,
        "target": {
            "parent_digest": target.parent_digest,
            "report_digest": target.report_digest,
            "revision": target.revision,
            "marker_role": target.marker_role,
            "interval": list(target.interval),
            "rule_id": target.rule_id,
        },
        "facts": {
            "revision": facts.revision,
            "parent_digest": facts.parent_digest,
            "report_digest": facts.report_digest,
            "rule_bundle": facts.rule_bundle,
            "rule_id": facts.rule_id,
            "dbu": facts.dbu,
            "registered_dbu": {str(key): value
                               for key, value in sorted(facts.registered_dbu.items())},
            "compatible_bundles": sorted(facts.compatible_bundles),
            "source_permitted": facts.source_permitted,
            "physical_relation": facts.physical_relation,
            "topology": facts.topology,
            "target_net": facts.target_net,
            "contributors": [{"net": item.net, "interval": list(item.interval)}
                             for item in facts.contributors],
            "protected": facts.protected,
            "remote_protected": facts.remote_protected,
            "placements_modifiable": facts.placements_modifiable,
            "values": {str(key): value
                       for key, value in sorted(facts.values.items())},
            "context": facts.context,
            "via_protected": facts.via_protected,
        },
        "source": {
            "seal_id": source.seal_id,
            "origin": source.origin,
            "split": source.split,
            "sealed": source.sealed,
            "reserved": source.reserved,
            "derived_from": list(source.derived_from),
            "declared_mode": source.declared_mode,
        },
        "registration": case.registration,
        "evidence_digest": case.evidence_digest,
        "required_observations": list(case.required_observations),
        "observations": list(case.observations),
        "aliases": list(case.aliases),
        "near_duplicates": list(case.near_duplicates),
        "material_id": case.material_id,
        "artifact_digest": case.artifact_digest,
    }


def formal_plan_digest_parts(scope_digest: str, query_digest: str,
                             cases_digest: str, evidence: str,
                             touched_identities: tuple[str, ...],
                             permits_digest: str, rescorer: str,
                             *, post_publish: bool = False) -> str:
    return canonical_digest({
        "scope": scope_digest,
        "query": query_digest,
        "cases": cases_digest,
        "evidence": evidence,
        "touched": list(touched_identities),
        "permits": permits_digest,
        "rescorer": rescorer,
        "post_publish": post_publish,
    })


def formal_plan_digests(plan: FormalP09Plan, *, post_publish: bool = False
                        ) -> tuple[str, str, str, str, str, str]:
    """Return plan/scope/query/cases/permits digests and rescorer identity."""
    scope_digest = canonical_digest(formal_scope_plain(plan.scope))
    query_digest = canonical_digest({
        "old": formal_pin_plain(plan.query.old),
        "new": formal_pin_plain(plan.query.new),
    })
    cases_digest = canonical_digest([_case_plain(case) for case in plan.cases])
    permits_digest = canonical_digest([
        {"seal_id": item.seal_id, "purposes": list(item.purposes),
         "async_transfer": item.async_transfer}
        for item in plan.permits])
    rescorer = ("" if plan.rescorer is None else
                f"{type(plan.rescorer).__module__}.{type(plan.rescorer).__qualname__}")
    plan_digest = formal_plan_digest_parts(
        scope_digest, query_digest, cases_digest, plan.frozen_evidence,
        plan.touched_identities, permits_digest, rescorer,
        post_publish=post_publish)
    return plan_digest, scope_digest, query_digest, cases_digest, permits_digest, rescorer


def formal_plan_record(plan: FormalP09Plan, *,
                       rescore_audit: str = "",
                       post_publish: bool = False) -> dict[str, object]:
    """Plain P09 record sealed into the formal index for replay verification."""
    (plan_digest, scope_digest, query_digest, cases_digest,
     permits_digest, rescorer) = formal_plan_digests(plan, post_publish=post_publish)
    return {
        "scope": formal_scope_plain(plan.scope),
        "query": {"old": formal_pin_plain(plan.query.old),
                  "new": formal_pin_plain(plan.query.new)},
        "evidence": plan.frozen_evidence,
        "touched_identities": list(plan.touched_identities),
        "cases_digest": cases_digest,
        "permits_digest": permits_digest,
        "rescorer": rescorer,
        "plan_digest": plan_digest,
        "scope_digest": scope_digest,
        "query_digest": query_digest,
        "evidence_digest": plan.frozen_evidence,
        "rescore_audit": rescore_audit,
        "post_publish": post_publish,
    }


def check_formal_independent(
    plan: FormalP09Plan, *,
    registration_digest: str, frozen_digest: str,
    published: tuple[str, ...],
    touched_families: tuple[str, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult]
    | None = None,
    anchor: FormalP09Anchor | None = None,
    claim: FormalClaim | None = None,
    design: FormalDesign | None = None,
) -> IndependentCheck:
    """Query old/new real bindings through main-line retrieval and match APIs.

    The plan must be anchored to the selected claim/design and P snapshot
    (``FormalP09Anchor``); mismatched scope/old pin/evidence or malformed
    plan/case inputs fail closed without raising TypeError/AttributeError.
    """
    if not isinstance(plan, FormalP09Plan):
        raise ValueError("invalid formal P09 plan")
    cases = plan.cases if isinstance(plan.cases, tuple) else ()
    problem = formal_p09_problem(plan, anchor, claim=claim, design=design)
    if problem:
        return _failed_formal_check(
            cases, problem, registration_digest, frozen_digest, published)
    assert isinstance(anchor, FormalP09Anchor)
    assert isinstance(plan.scope, FormalScope)
    assert isinstance(plan.query, FormalRetrievalQuery)
    try:
        (plan_digest, scope_digest, query_digest, cases_digest,
         permits_digest, _rescorer) = formal_plan_digests(plan)
    except Exception as exc:
        return _failed_formal_check(
            cases, f"invalid P09 plan digest: {type(exc).__name__}: {exc}",
            registration_digest, frozen_digest, published)

    def failed(reason: str) -> IndependentCheck:
        return replace(
            _failed_formal_check(cases, reason, registration_digest,
                                 frozen_digest, published),
            evidence_digest=plan.frozen_evidence, scope_digest=scope_digest,
            query_digest=query_digest, cases_digest=cases_digest,
            permits_digest=permits_digest, plan_digest=plan_digest)

    case_digests = tuple(
        (case.name, case.artifact_digest) for case in cases
        if isinstance(case, FormalIndependentCase))
    effective_rescore = rescore
    if effective_rescore is None and plan.rescorer is not None:
        request = RescoreRequest(
            rows=(), cases=case_digests,
            old_commit=plan.query.old.commit_id,
            new_commit=plan.query.new.commit_id,
            registration_digest=registration_digest,
            frozen_digest=frozen_digest,
            evidence_digest=plan.frozen_evidence)
        effective_rescore = rescore_adapter(plan.rescorer, request)
    try:
        loaded = plan.retrieval.bind(plan.query)
    except Exception as exc:
        return failed(f"retrieval failed: {type(exc).__name__}: {exc}")
    if (not isinstance(loaded, tuple) or len(loaded) != 2
            or not isinstance(loaded[0], Binding)
            or not isinstance(loaded[1], Binding)):
        return failed("invalid retrieval bindings")
    old_binding, new_binding = loaded
    scope_problem = _scope_problem(plan.scope, plan.query, old_binding, new_binding)
    converted: list[IndependentCase] = []
    seen_names: set[str] = set()
    seen_families: set[str] = set()
    seen_identities: set[str] = set()
    for case in cases:
        if not isinstance(case, FormalIndependentCase):
            continue
        identities = _case_identities(case)
        isolation = independence_problem(
            case.name, case.family, case.aliases, identities,
            seen_names=seen_names, seen_families=seen_families,
            seen_identities=seen_identities,
            touched_families=touched_families,
            touched_identities=plan.touched_identities)
        isolated = isolation == "" and _source_ok(case, plan.permits)
        if isinstance(case.name, str):
            seen_names.add(case.name)
        if isinstance(case.family, str):
            seen_families.add(case.family)
        for alias in case.aliases:
            seen_families.add(alias)
        seen_identities.update(identities)
        problem_text = ""
        try:
            outcome = retrieval_scope(
                old_binding, new_binding, case.target, case.facts,
                experience_id=plan.scope.experience_id,
                old_revision=plan.scope.old_revision,
                new_revision=plan.scope.new_revision,
                claim=plan.scope.claim, retain=bool(case.retain), budget=1)
            if scope_problem:
                old_hit = new_hit = new_excluded = False
            else:
                old_hit = outcome.old_hit
                new_hit = outcome.new_hit
                new_excluded = outcome.new_excluded
            observed = _observed_case(case)
        except Exception as exc:
            old_hit = new_hit = new_excluded = False
            observed = False
            problem_text = f"retrieval failed: {type(exc).__name__}: {exc}"
        converted.append(IndependentCase(
            name=case.name, retain=bool(case.retain), old_hit=old_hit,
            new_hit=new_hit, new_excluded=new_excluded,
            observed=observed, isolated=isolated,
            family=case.family, registration=case.registration,
            required=case.required_observations,
            observations=case.observations,
            evidence=case.evidence_digest, problem=problem_text,
            old_miss=plan.scope.add))
    result = check_independent(
        tuple(converted), registration_digest=registration_digest,
        frozen_digest=frozen_digest, published=published,
        touched_families=touched_families, rescore=effective_rescore,
        evidence_digest=plan.frozen_evidence, require_evidence=True)
    return replace(
        result, evidence_digest=plan.frozen_evidence,
        scope_digest=scope_digest, query_digest=query_digest,
        cases_digest=cases_digest, permits_digest=permits_digest,
        plan_digest=plan_digest)
