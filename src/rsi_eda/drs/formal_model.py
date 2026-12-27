"""Formal P99 data model. This is a parallel path and never the controlled entry.

Every object here is offline data only: no tool, container, KLayout or network is
touched on import or construction.  The controlled modules in ``drs`` keep
their own constants, defaults and CLI semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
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


def is_digest(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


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

    def validate(self) -> None:
        if not self.seal_id.strip() or not self.task_id.strip():
            raise ValueError("claim source needs seal and task identifiers")
        if not self.input_digest.strip():
            raise ValueError("claim source needs an input digest")
        if not self.split.strip():
            raise ValueError("claim source needs a split")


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
        if not self.claim_id.strip() or not self.origin.strip():
            raise ValueError("formal claim needs a claim id and origin")
        self.prefix.validate()
        self.source.validate()
        if proposition_problem(self.proposition):
            raise ValueError(proposition_problem(self.proposition))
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
        if not self.authorization.strip():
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


@dataclass(frozen=True)
class FormalDesign:
    """Multiple metrics, one active variable, frozen fixed quantities and tolerance."""

    pair_id: str
    metric: str
    metrics: tuple[str, ...]
    variable: str
    fixed: tuple[str, ...]
    actions: tuple[str, ...]
    scope: Interval
    unit: str
    tolerance: int
    expected: tuple[str, str]

    def validate(self) -> None:
        if not self.pair_id.strip() or not self.metric.strip():
            raise ValueError("formal design needs pair id and primary metric")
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
        if not isinstance(self.pair_id, str) or not self.pair_id.strip():
            raise ValueError("pair booking needs a pair id")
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
    """Frozen authorization manifest; the tool allowlist is part of its digest."""

    authorization: str
    tools: tuple[str, ...]
    digest: str

    def verify(self) -> None:
        if (not isinstance(self.authorization, str) or not self.authorization.strip()):
            raise ValueError("missing formal authorization")
        if (not isinstance(self.tools, tuple) or not self.tools
                or any(not isinstance(t, str) or not t.strip() for t in self.tools)
                or len(set(self.tools)) != len(self.tools)):
            raise ValueError("missing formal tool allowlist")
        expected = canonical_digest(
            {"authorization": self.authorization, "tools": list(self.tools)})
        if self.digest != expected:
            raise ValueError("changed formal manifest")


def freeze_manifest(authorization: str, tools: tuple[str, ...]) -> FormalManifest:
    manifest = FormalManifest(
        authorization,
        tools,
        canonical_digest({"authorization": authorization, "tools": list(tools)}),
    )
    manifest.verify()
    return manifest


@dataclass(frozen=True)
class FormalPolicy:
    required_drc: int = 4
    retries: int = 0
    rebuilds: int = 0
    allow_add: bool = False
    learn_refuted: bool = True
    max_repeats: int = 1

    def validate(self) -> None:
        if type(self.required_drc) is not int or self.required_drc < 4:
            raise ValueError("formal policy needs at least four DRC slots")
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
    receipt: Settlement | None = None
    check: IndependentCheck | None = None
    reasons: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    hits: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    pending: str = ""
    formal: Literal[True] = True
    controlled: Literal[False] = False
