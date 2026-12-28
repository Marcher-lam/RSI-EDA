"""Formal P99 data model. This is a parallel path and never the controlled entry.

Every object here is offline data only: no tool, container, KLayout or network is
touched on import or construction.  The controlled modules in ``drs`` keep
their own constants, defaults and CLI semantics.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rsi_eda.core.geometry import Interval
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.request import canonical_digest

if TYPE_CHECKING:
    from rsi_eda.drs.formal_validation import IndependentCheck
    from rsi_eda.memory.commit import Settlement

FormalStatus = Literal["SUPPORTED", "REFUTED", "INCONCLUSIVE", "INVALID", "STALLED"]
Side = Literal["C", "T"]

_OUTCOMES = frozenset({"clean", "violation"})
_PLACEHOLDERS = ("tbd", "todo", "pending", "unknown")
_PAIR_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def is_digest(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def valid_pair_id(value: object) -> bool:
    """A pair id is one safe path segment used in derived output names."""
    return (isinstance(value, str) and bool(_PAIR_ID.fullmatch(value))
            and value not in (".", "..") and ".." not in value)


def proposition_problem(proposition: object) -> str:
    """Structural falsifiability check; semantics belong to the runtime reports."""
    if not isinstance(proposition, str):
        return "proposition must be a string"
    text = proposition.strip()
    if not text or "\n" in text or len(text) < 8 or len(text) > 400:
        return "proposition must be one short sentence"
    if text.endswith("?") or any(word in text.lower() for word in _PLACEHOLDERS):
        return "proposition is not falsifiable"
    return ""


def expected_problem(expected: object) -> str:
    if (not isinstance(expected, (tuple, list)) or len(expected) != 2
            or any(not isinstance(value, str) or value not in _OUTCOMES
                   for value in expected)):
        return "expected must be two outcomes: clean or violation"
    return ""


def add_authorized(authorization: str) -> bool:
    """Token-exact add-path permission; never a substring of another word."""
    return "add" in re.split(r"[^a-z0-9]+", authorization.lower())


@dataclass(frozen=True)
class PrefixBinding:
    digest: str
    index_sha: str
    commit: str
    snapshot: str

    def validate(self) -> None:
        if not is_digest(self.digest) or not is_digest(self.index_sha):
            raise ValueError("prefix binding needs digest and index sha256")
        if not self.commit or not self.snapshot:
            raise ValueError("prefix binding needs commit and snapshot")


@dataclass(frozen=True)
class ClaimSource:
    seal_id: str
    task_id: str
    input_digest: str
    split: str
    sealed: bool

    def validate(self) -> None:
        if not isinstance(self.seal_id, str) or not self.seal_id.strip():
            raise ValueError("claim source needs a seal identifier")
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("claim source needs a task identifier")
        if not is_digest(self.input_digest):
            raise ValueError("claim source input digest must be sha256")
        if not isinstance(self.split, str) or not self.split.strip():
            raise ValueError("claim source needs a split")
        if not isinstance(self.sealed, bool):
            raise ValueError("claim source sealed flag must be boolean")


@dataclass(frozen=True)
class FormalEvidence:
    path: str
    sha256: str

    def validate(self) -> None:
        if not self.path or not is_digest(self.sha256):
            raise ValueError("formal evidence needs path and sha256")


@dataclass(frozen=True)
class FormalClaim:
    claim_id: str
    origin: str
    prefix: PrefixBinding
    source: ClaimSource
    proposition: str
    metric: str
    rule_bundle: str
    layer: int
    roles: tuple[str, str]
    scope: Interval
    action: str
    expected: tuple[str, str]
    opening_revision: int | None
    evidence: tuple[FormalEvidence, ...]
    permits: tuple[LearningPermit, ...]
    authorization: str
    experience_id: str | None = None

    def validate_static(self) -> None:
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise ValueError("formal claim needs a claim id")
        if not isinstance(self.origin, str) or not self.origin.strip():
            raise ValueError("formal claim needs an origin")
        self.prefix.validate()
        self.source.validate()
        problem = proposition_problem(self.proposition)
        if problem:
            raise ValueError(problem)
        if (not self.metric.strip() or not self.rule_bundle.strip()
                or not self.action.strip()):
            raise ValueError("formal claim needs metric, rule bundle and action")
        if type(self.layer) is not int or self.layer < 0:
            raise ValueError("formal claim needs a nonnegative layer")
        if (len(self.roles) != 2 or any(not isinstance(r, str) or not r.strip()
                                        for r in self.roles)
                or len(set(self.roles)) != 2):
            raise ValueError("formal claim needs two distinct roles")
        if (type(self.scope.lo) is not int or type(self.scope.hi) is not int
                or self.scope.lo > self.scope.hi):
            raise ValueError("formal claim needs a valid scope interval")
        problem = expected_problem(self.expected)
        if problem:
            raise ValueError(problem)
        if self.opening_revision is not None:
            if type(self.opening_revision) is not int or self.opening_revision < 1:
                raise ValueError("opening revision must be a positive integer or null")
            if not self.experience_id or not self.experience_id.strip():
                raise ValueError("opening revision needs an experience id")
        elif self.experience_id is not None and not self.experience_id.strip():
            raise ValueError("experience id must be non-empty or null")
        if not self.evidence:
            raise ValueError("formal claim needs frozen evidence digests")
        for item in self.evidence:
            item.validate()
        if not self.permits or any(not isinstance(p, LearningPermit) for p in self.permits):
            raise ValueError("formal claim needs learning permits")
        if not isinstance(self.authorization, str) or not self.authorization.strip():
            raise ValueError("formal claim needs an authorization")


@dataclass(frozen=True)
class ClaimRegistration:
    version: int
    claims: tuple[FormalClaim, ...]

    def validate(self) -> None:
        if self.version != 1:
            raise ValueError("unsupported claim registration version")
        seen: set[str] = set()
        for claim in self.claims:
            claim.validate_static()
            if claim.claim_id in seen:
                raise ValueError(f"duplicate claim id: {claim.claim_id}")
            seen.add(claim.claim_id)


def marker_bbox(key: str) -> tuple[int, int, int, int] | None:
    """Read the DBU bbox carried by one normalized marker key."""
    if not isinstance(key, str):
        return None
    try:
        data = json.loads(key)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    bbox = data.get("bbox")
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(type(value) is not int for value in bbox)):
        return None
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        return None
    return (bbox[0], bbox[1], bbox[2], bbox[3])


def marker_in_window(key: str, window: tuple[int, int, int, int]) -> bool:
    """True when one marker bbox intersects the registered DBU window."""
    bbox = marker_bbox(key)
    if bbox is None:
        return False
    return not (bbox[2] < window[0] or bbox[0] > window[2]
                or bbox[3] < window[1] or bbox[1] > window[3])


def select_target_markers(
    target_rule: str, window: tuple[int, int, int, int] | None,
    markers: tuple[tuple[str, str, int], ...],
) -> tuple[tuple[str, str, int], ...]:
    """Filter full DRC markers to the preregistered target rule/window."""
    if not target_rule:
        return tuple(markers)
    rows: list[tuple[str, str, int]] = []
    for rule, key, mult in markers:
        if rule != target_rule:
            continue
        if window is not None and not marker_in_window(key, window):
            continue
        rows.append((rule, key, mult))
    return tuple(rows)


def target_stage_outcome(
    design: "FormalDesign",
    initial_markers: tuple[tuple[str, str, int], ...] | None,
    markers: tuple[tuple[str, str, int], ...],
) -> tuple[str, int, int, int]:
    """Derive (outcome, initial_count, new_count, remaining_count).

    Initial stage: violation when target-window markers exist.  Final stage:
    counts are relative to the initial target markers; outcome is violation
    when any target-window marker remains or is newly added.  With an empty
    ``target_rule`` the full marker set is the target, preserving the
    existing whole-image semantics.
    """
    target = select_target_markers(design.target_rule, design.window, markers)
    initial_count = 0
    if initial_markers is not None:
        initial_target = select_target_markers(
            design.target_rule, design.window, initial_markers)
        initial_count = sum(mult for _, _, mult in initial_target)
        prior: dict[tuple[str, str], int] = {}
        for rule, key, mult in initial_target:
            prior[(rule, key)] = prior.get((rule, key), 0) + mult
        current: dict[tuple[str, str], int] = {}
        for rule, key, mult in target:
            current[(rule, key)] = current.get((rule, key), 0) + mult
        remaining = sum(min(prior.get(k, 0), v) for k, v in current.items())
        new_count = sum(max(0, v - prior.get(k, 0)) for k, v in current.items())
        outcome = "violation" if (new_count > 0 or remaining > 0) else "clean"
        return outcome, initial_count, new_count, remaining
    current_count = sum(mult for _, _, mult in target)
    return ("violation" if current_count else "clean"), current_count, 0, current_count


@dataclass(frozen=True)
class FormalDesign:
    """Registered formal design: section 3.3.1 fields are explicit and checked.

    ``initial`` is the expected initial outcome per side, ``expected`` the
    registered final outcome per side, ``derived`` the permitted derived
    quantities, ``action_map`` the registered action per side (identical on
    both sides), ``criteria`` the conclusion rule, ``measure`` the measurement
    interval and ``budget_drc`` the registered DRC budget.
    """

    pair_id: str
    metric: str
    metrics: tuple[str, ...]
    variable: str
    fixed: tuple[str, ...]
    actions: tuple[str, ...]
    rule_bundle: str
    initial: tuple[str, str]
    derived: tuple[str, ...]
    action_map: tuple[tuple[str, str], ...]
    criteria: str
    measure: tuple[int, int]
    scope: Interval
    unit: str
    tolerance: int
    expected: tuple[str, str]
    budget_drc: int
    target_rule: str = ""
    window: tuple[int, int, int, int] | None = None
    physical_relation: str = "spacing"
    topology: str = "via"
    exclusive_lower: bool = False

    def validate(self) -> None:
        if not isinstance(self.pair_id, str) or not self.pair_id.strip():
            raise ValueError("formal design needs a pair id")
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError("formal design needs a primary metric")
        if (not self.metrics or any(not isinstance(m, str) or not m.strip()
                                    for m in self.metrics)
                or len(set(self.metrics)) != len(self.metrics)
                or self.metric not in self.metrics):
            raise ValueError("formal design metrics must be unique and include the primary")
        if not isinstance(self.variable, str) or not self.variable.strip():
            raise ValueError("formal design needs one active variable")
        if (not self.fixed or any(not isinstance(f, str) or not f.strip()
                                  for f in self.fixed)
                or len(set(self.fixed)) != len(self.fixed)
                or self.variable in self.fixed):
            raise ValueError("formal design needs distinct fixed quantities")
        if (not self.actions or any(not isinstance(a, str) or not a.strip()
                                    for a in self.actions)
                or len(set(self.actions)) != len(self.actions)):
            raise ValueError("formal design needs registered actions")
        if not isinstance(self.rule_bundle, str) or not self.rule_bundle.strip():
            raise ValueError("formal design needs a rule bundle")
        problem = expected_problem(self.initial)
        if problem:
            raise ValueError("formal design initial states: " + problem)
        if (not isinstance(self.derived, tuple) or not self.derived
                or any(not isinstance(d, str) or not d.strip() for d in self.derived)
                or len(set(self.derived)) != len(self.derived)
                or self.variable in self.derived):
            raise ValueError("formal design needs allowed derived quantities")
        if (not isinstance(self.action_map, tuple) or len(self.action_map) != 2
                or any(not isinstance(item, tuple) or len(item) != 2
                       for item in self.action_map)
                or {item[0] for item in self.action_map} != {"C", "T"}
                or any(not isinstance(item[1], str) or not item[1].strip()
                       or item[1] not in self.actions for item in self.action_map)
                or self.action_map[0][1] != self.action_map[1][1]):
            raise ValueError("formal design needs one action map for both sides")
        if not isinstance(self.criteria, str) or len(self.criteria.strip()) < 4:
            raise ValueError("formal design needs a conclusion criterion")
        if (not isinstance(self.measure, tuple) or len(self.measure) != 2
                or any(type(value) is not int for value in self.measure)
                or self.measure[0] > self.measure[1]):
            raise ValueError("formal design needs a measurement interval")
        if (type(self.scope.lo) is not int or type(self.scope.hi) is not int
                or self.scope.lo > self.scope.hi):
            raise ValueError("formal design needs a valid scope interval")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("formal design needs a unit")
        if type(self.tolerance) is not int or self.tolerance < 0:
            raise ValueError("formal design needs a nonnegative tolerance")
        problem = expected_problem(self.expected)
        if problem:
            raise ValueError(problem)
        if type(self.budget_drc) is not int or self.budget_drc != 4:
            raise ValueError("formal design budget is four registered DRCs")
        if not isinstance(self.target_rule, str) or (
                self.target_rule and not self.target_rule.strip()):
            raise ValueError("formal design target rule must be a string")
        if self.window is not None:
            if not self.target_rule:
                raise ValueError("target window needs a target rule")
            if (not isinstance(self.window, tuple) or len(self.window) != 4
                    or any(type(value) is not int for value in self.window)
                    or self.window[0] > self.window[2]
                    or self.window[1] > self.window[3]):
                raise ValueError("formal design target window is invalid")
        if (not isinstance(self.physical_relation, str)
                or not self.physical_relation.strip()):
            raise ValueError("formal design needs a physical relation")
        if not isinstance(self.topology, str) or not self.topology.strip():
            raise ValueError("formal design needs a topology")
        if not isinstance(self.exclusive_lower, bool):
            raise ValueError("formal design exclusive lower flag must be boolean")

    @property
    def action(self) -> str:
        return self.action_map[0][1]


@dataclass(frozen=True)
class PairBooking:
    pair_id: str
    claim_id: str
    base_commit: str
    base_snapshot: str
    block: str
    inputs: tuple[str, ...]
    required_drc: int
    repeat: int
    seed: int
    manifest: str
    output: str

    def validate(self) -> None:
        if not valid_pair_id(self.pair_id):
            raise ValueError("pair booking needs a safe pair id")
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise ValueError("pair booking needs a claim id")
        if not isinstance(self.base_commit, str) or not self.base_commit.strip():
            raise ValueError("pair booking needs a base commit")
        if not isinstance(self.base_snapshot, str) or not self.base_snapshot.strip():
            raise ValueError("pair booking needs a base snapshot")
        if not isinstance(self.block, str) or not self.block.strip():
            raise ValueError("pair booking needs a block")
        if (not isinstance(self.inputs, tuple) or not self.inputs
                or any(not isinstance(i, str) or not i.strip() for i in self.inputs)):
            raise ValueError("pair booking needs input digests")
        if type(self.required_drc) is not int or self.required_drc < 4:
            raise ValueError("pair booking needs at least four formal DRCs")
        if type(self.repeat) is not int or self.repeat < 1:
            raise ValueError("pair booking needs a positive repeat number")
        if type(self.seed) is not int:
            raise ValueError("pair booking needs an integer seed")
        if not isinstance(self.manifest, str) or not is_digest(self.manifest):
            raise ValueError("pair booking needs a frozen manifest digest")
        if (not isinstance(self.output, str) or not self.output
                or not self.output.startswith("/") or ".." in self.output.split("/")):
            raise ValueError("pair booking needs an absolute exclusive output directory")


@dataclass(frozen=True)
class FormalManifest:
    """Frozen authorization manifest bound to P, registration and the tool allowlist."""

    authorization: str
    tools: tuple[str, ...]
    prefix_digest: str
    index_sha: str
    registration_sha256: str
    digest: str

    def verify(self) -> None:
        if not isinstance(self.authorization, str) or not self.authorization.strip():
            raise ValueError("missing formal authorization")
        if (not isinstance(self.tools, tuple) or not self.tools
                or any(not isinstance(t, str) or not t.strip() for t in self.tools)
                or len(set(self.tools)) != len(self.tools)):
            raise ValueError("missing formal tool allowlist")
        if not is_digest(self.prefix_digest) or not is_digest(self.index_sha):
            raise ValueError("formal manifest needs prefix and index pins")
        if not is_digest(self.registration_sha256):
            raise ValueError("formal manifest needs a registration digest")
        expected = canonical_digest({
            "authorization": self.authorization,
            "tools": list(self.tools),
            "prefix_digest": self.prefix_digest,
            "index_sha": self.index_sha,
            "registration_sha256": self.registration_sha256,
        })
        if self.digest != expected:
            raise ValueError("changed formal manifest")


def freeze_manifest(authorization: str, tools: tuple[str, ...], prefix_digest: str,
                    index_sha: str, registration_sha256: str) -> FormalManifest:
    manifest = FormalManifest(
        authorization, tools, prefix_digest, index_sha, registration_sha256,
        canonical_digest({
            "authorization": authorization,
            "tools": list(tools),
            "prefix_digest": prefix_digest,
            "index_sha": index_sha,
            "registration_sha256": registration_sha256,
        }))
    manifest.verify()
    return manifest


@dataclass(frozen=True)
class FormalFreeze:
    """Externally supplied pre-run anchors and approved permits (never self-declared)."""

    prefix_digest: str
    index_sha: str
    commit: str
    snapshot: str
    registration_sha256: str
    manifest_digest: str
    permits: tuple[LearningPermit, ...]
    authorization: str
    p09_evidence: str = ""

    def validate(self) -> None:
        if not is_digest(self.prefix_digest) or not is_digest(self.index_sha):
            raise ValueError("formal freeze needs prefix and index pins")
        if not self.commit or not self.snapshot:
            raise ValueError("formal freeze needs commit and snapshot")
        if not is_digest(self.registration_sha256):
            raise ValueError("formal freeze needs a registration digest")
        if not is_digest(self.manifest_digest):
            raise ValueError("formal freeze needs a manifest digest")
        if (not isinstance(self.permits, tuple) or not self.permits
                or any(not isinstance(p, LearningPermit) for p in self.permits)):
            raise ValueError("formal freeze needs approved permits")
        if not isinstance(self.authorization, str) or not self.authorization.strip():
            raise ValueError("formal freeze needs an authorization")
        if self.p09_evidence != "" and not is_digest(self.p09_evidence):
            raise ValueError("formal freeze p09 evidence must be a sha256 digest")


@dataclass(frozen=True)
class FormalPolicy:
    required_drc: int = 4
    retries: int = 0
    rebuilds: int = 0
    allow_add: bool = False
    learn_refuted: bool = True
    max_repeats: int = 1

    def validate(self) -> None:
        if type(self.required_drc) is not int or self.required_drc != 4:
            raise ValueError("formal policy is limited to four registered DRCs")
        if type(self.retries) is not int or self.retries != 0:
            raise ValueError("formal path does not retry")
        if type(self.rebuilds) is not int or self.rebuilds != 0:
            raise ValueError("formal path does not rebuild")
        if type(self.max_repeats) is not int or self.max_repeats < 1:
            raise ValueError("invalid formal repeat limit")
        if not isinstance(self.allow_add, bool) or not isinstance(self.learn_refuted, bool):
            raise ValueError("invalid formal policy flag")


@dataclass(frozen=True)
class FormalVerdict:
    status: FormalStatus
    reasons: tuple[str, ...] = ()
    g2: tuple[str, str] = ("", "")
    reports: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormalRunResult:
    index: Path
    planned: int
    valid: int
    supported: int
    refuted: int
    inconclusive: int
    confounded: int
    invalid: int
    stalled: int
    spent: int
    remaining: int
    held: int = 0
    receipt: Settlement | None = None
    check: IndependentCheck | None = None
    reasons: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    hits: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    pending: str = ""
    published: bool = False
    usage: dict[str, int] = field(default_factory=dict)
    supported_policy: str = ""
    p09_plan_digest: str = ""
    formal: Literal[True] = True
    controlled: Literal[False] = False
