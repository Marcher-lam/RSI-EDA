"""Independent formal revalidation: real retrieval scope, isolation, pins, rescore."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from rsi_eda.drs.formal_model import FormalClaim, FormalDesign
from rsi_eda.drs.validation import (
    independence_problem,
    observations_complete,
    retrieval_scope,
)
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import LearningPermit, SealedSource, admit_learning
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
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


def rescore_adapter(rescorer: Rescorer,
                    request: RescoreRequest
                    ) -> Callable[[tuple[IndependentRow, ...]], RescoreResult]:
    """Wrap one injected scorer; exceptions become a failed rescore result."""
    if not isinstance(request, RescoreRequest):
        raise ValueError("invalid rescore request")

    def call(rows: tuple[IndependentRow, ...]) -> RescoreResult:
        try:
            result = rescorer.score(replace(request, rows=rows))
        except Exception as exc:
            return RescoreResult("failed", reason=f"{type(exc).__name__}: {exc}")
        return result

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
    recorded as an error, never raised.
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
            if isinstance(value, RescoreResult):
                detail = value.reason or value.score or "no detail"
                if value.status == "ok":
                    if (not isinstance(value.score, str) or not value.score.strip()
                            or not isinstance(value.audit_digest, str)
                            or not value.audit_digest.strip()):
                        score = "error: invalid rescore result"
                        rescore_error = True
                    else:
                        score = value.score
                        audit = value.audit_digest
                elif value.status in ("failed", "conflict", "missing"):
                    score = f"error: rescore {value.status}: {detail}"
                    if isinstance(value.audit_digest, str):
                        audit = value.audit_digest
                    rescore_error = True
                else:
                    score = f"error: invalid rescore status: {value.status!r}"
                    rescore_error = True
            elif isinstance(value, str):
                score = value
            else:
                score = f"error: invalid rescore result: {type(value).__name__}"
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


def _bind_pin(pin: FormalSnapshotPin, label: str) -> Binding:
    if not isinstance(pin, FormalSnapshotPin):
        raise ValueError(f"invalid {label} snapshot pin")
    root = Path(pin.store_root)
    if not root.is_absolute():
        raise ValueError(f"{label} store root must be absolute")
    for value, name in ((pin.commit_id, "commit"), (pin.snapshot_id, "snapshot"),
                        (pin.snapshot_sha256, "snapshot digest")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing {label} {name} pin")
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


def formal_scope(claim: FormalClaim, design: FormalDesign) -> FormalScope:
    """Derive the frozen old/new revision scope from a registered formal pair."""
    design.validate()
    claim.validate_static()
    if claim.experience_id is None or claim.opening_revision is None:
        raise ValueError("formal scope requires an opening experience revision")
    if (claim.metric != design.metric or claim.action != design.action
            or claim.expected != design.expected
            or claim.rule_bundle != design.rule_bundle
            or not (claim.scope.lo <= design.scope.lo <= design.scope.hi
                    <= claim.scope.hi)):
        raise ValueError("claim and design are not aligned")
    old = (Observation(design.variable, "gte", claim.scope.lo, design.unit),
           Observation(design.variable, "lte", claim.scope.hi, design.unit))
    new = (Observation(design.variable, "gte", design.scope.lo, design.unit),
           Observation(design.variable, "lte", design.scope.hi, design.unit))
    return FormalScope(claim.experience_id, claim.opening_revision,
                       claim.opening_revision + 1, claim.proposition, old, new)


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


def _scope_problem(scope: FormalScope, query: FormalRetrievalQuery,
                   old_binding: Binding, new_binding: Binding) -> str:
    if old_binding.status != "LOADED" or new_binding.status != "LOADED":
        return "scope not reproduced"
    if (old_binding.commit_id != query.old.commit_id
            or old_binding.snapshot_id != query.old.snapshot_id
            or old_binding.snapshot_sha256 != query.old.snapshot_sha256
            or new_binding.commit_id != query.new.commit_id
            or new_binding.snapshot_id != query.new.snapshot_id
            or new_binding.snapshot_sha256 != query.new.snapshot_sha256
            or not old_binding.commit_id or not new_binding.commit_id
            or old_binding.commit_id == new_binding.commit_id
            or old_binding.retrieval_strategy != new_binding.retrieval_strategy):
        return "scope not reproduced"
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
    for value in (case.material_id, case.artifact_digest, *case.near_duplicates):
        if isinstance(value, str) and value.strip():
            values.append(value)
    return tuple(values)


def _failed_formal_check(cases: tuple[FormalIndependentCase, ...], reason: str,
                         registration_digest: str, frozen_digest: str,
                         published: tuple[str, ...]) -> IndependentCheck:
    rows: list[IndependentRow] = []
    for case in cases:
        name = case.name if isinstance(case, FormalIndependentCase) else ""
        keep = case.retain if isinstance(case, FormalIndependentCase) and type(
            case.retain) is bool else False
        rows.append(IndependentRow(
            str(name) if isinstance(name, str) else "", keep, False, False, reason))
    return IndependentCheck(tuple(rows), False, registration_digest, frozen_digest,
                            len(published), "not_applicable")


def check_formal_independent(
    plan: FormalP09Plan, *,
    registration_digest: str, frozen_digest: str,
    published: tuple[str, ...],
    touched_families: tuple[str, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult]
    | None = None,
) -> IndependentCheck:
    """Query old/new real bindings through main-line retrieval and match APIs.

    Cases are converted to the shared ``check_independent`` record after real
    retrieval/isolation/observation checks so publication, registration,
    duplicate-name, family and rescore convergence semantics stay unified.
    """
    if not isinstance(plan, FormalP09Plan) or not isinstance(
            plan.cases, tuple):
        raise ValueError("invalid formal P09 plan")
    cases = plan.cases
    case_digests = tuple(
        (case.name if isinstance(case.name, str) else "",
         case.artifact_digest if isinstance(case.artifact_digest, str) else "")
        for case in cases)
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
        return _failed_formal_check(
            cases, f"retrieval failed: {type(exc).__name__}: {exc}",
            registration_digest, frozen_digest, published)
    if (not isinstance(loaded, tuple) or len(loaded) != 2
            or not isinstance(loaded[0], Binding)
            or not isinstance(loaded[1], Binding)):
        return _failed_formal_check(
            cases, "invalid retrieval bindings", registration_digest,
            frozen_digest, published)
    old_binding, new_binding = loaded
    scope_problem = _scope_problem(plan.scope, plan.query, old_binding, new_binding)
    converted: list[IndependentCase] = []
    seen_names: set[str] = set()
    seen_families: set[str] = set()
    seen_identities: set[str] = set()
    for case in cases:
        if not isinstance(case, FormalIndependentCase):
            raise ValueError("invalid formal independent case")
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
            if isinstance(alias, str):
                seen_families.add(alias)
        seen_identities.update(identities)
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
        converted.append(IndependentCase(
            name=case.name, retain=bool(case.retain), old_hit=old_hit,
            new_hit=new_hit, new_excluded=new_excluded,
            observed=_observed_case(case), isolated=isolated,
            family=case.family, registration=case.registration,
            required=case.required_observations,
            observations=case.observations,
            evidence=case.evidence_digest))
    evidence = plan.frozen_evidence if isinstance(
        plan.frozen_evidence, str) else ""
    return check_independent(
        tuple(converted), registration_digest=registration_digest,
        frozen_digest=frozen_digest, published=published,
        touched_families=touched_families, rescore=effective_rescore,
        evidence_digest=evidence, require_evidence=True)
