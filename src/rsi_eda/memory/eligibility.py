"""L02: screen sealed sources for learning."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Purpose = Literal["learn", "dispute", "selection", "skill_evidence"]

_PURPOSES = frozenset({"learn", "dispute", "selection", "skill_evidence"})
_KNOWN_ORIGINS = frozenset({"wide", "drs", "repair", "acceptance", "evaluation"})
_FORBIDDEN_ORIGINS = frozenset({"acceptance", "evaluation"})
_ELIGIBLE_SPLIT = "development"


@dataclass(frozen=True)
class SealedSource:
    seal_id: str
    origin: str
    split: str
    sealed: bool
    reserved: bool = False
    derived_from: tuple[str, ...] = ()
    declared_mode: str | None = None


@dataclass(frozen=True)
class LearningPermit:
    seal_id: str
    purposes: tuple[str, ...]
    async_transfer: bool = False


@dataclass(frozen=True)
class SourceRef:
    seal_id: str
    origin: str
    split: str
    purpose: str


@dataclass(frozen=True)
class SourceDecision:
    admitted: bool
    reason: str
    source_ref: SourceRef | None


def provenance_problem(seal: SealedSource) -> str | None:
    """Return why a sealed source cannot flow back, using verified provenance only."""
    if seal.origin not in _KNOWN_ORIGINS:
        return f"unknown source provenance {seal.origin!r}"
    if seal.origin in _FORBIDDEN_ORIGINS:
        return f"source provenance {seal.origin!r} cannot flow back"
    for parent in seal.derived_from:
        if parent in _FORBIDDEN_ORIGINS:
            return f"derivation includes {parent!r} which cannot flow back"
        if parent not in _KNOWN_ORIGINS:
            return f"unknown derivation source {parent!r}"
    if seal.split != _ELIGIBLE_SPLIT:
        return f"split {seal.split!r} is not eligible for learning"
    if seal.reserved:
        return "reserved source cannot be transferred"
    if seal.declared_mode is not None and seal.declared_mode != seal.origin:
        return "declared label does not match verified provenance"
    return None


def admit_learning(
    seal: SealedSource, purpose: str, permits: Sequence[LearningPermit]
) -> SourceDecision:
    if purpose not in _PURPOSES:
        return SourceDecision(False, f"unknown purpose {purpose!r}", None)
    if not seal.sealed:
        return SourceDecision(False, "source is not sealed", None)
    problem = provenance_problem(seal)
    if problem is not None:
        return SourceDecision(False, problem, None)
    permit = next((item for item in permits if item.seal_id == seal.seal_id), None)
    if permit is None or purpose not in permit.purposes:
        return SourceDecision(False, f"permit missing for purpose {purpose}", None)
    if seal.origin == "repair" and not permit.async_transfer:
        return SourceDecision(
            False, "repair source requires approved async transfer", None
        )
    return SourceDecision(
        True, "", SourceRef(seal.seal_id, seal.origin, seal.split, purpose)
    )
