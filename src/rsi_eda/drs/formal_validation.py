"""Independent formal revalidation: hits, exclusions, isolation and frozen pins."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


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


def check_independent(cases: tuple[IndependentCase, ...], *,
                      registration_digest: str, frozen_digest: str,
                      published: tuple[str, ...],
                      touched_families: tuple[str, ...] = (),
                      rescore: Callable[[tuple[IndependentRow, ...]], str] | None = None
                      ) -> IndependentCheck:
    """Revalidate independent tasks without touching any tool or archive.

    The live registration digest must equal the externally frozen expected
    digest; publication events must be unique (at most one publication); every
    case must carry its own matching registration, a non-empty untouched
    family, complete observations and the registered hit/exclusion pattern.
    A failing optional rescore callable is recorded as an error, never raised.
    """
    binder = ""
    if not registration_digest or not frozen_digest or registration_digest != frozen_digest:
        binder = "registration digest changed"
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
        elif not case.observed:
            reason = "observations incomplete"
        elif (case.required
              and not set(case.required).issubset(set(case.observations))):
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
    rescore_error = False
    if rescore is not None:
        try:
            score = rescore(frozen_rows)
        except Exception as exc:  # fail closed and keep sealing possible
            score = f"error: {type(exc).__name__}: {exc}"
            rescore_error = True
    passed = (bool(frozen_rows) and {row.keep for row in frozen_rows} == {True, False}
              and not any(row.reason for row in frozen_rows)
              and not publication and not binder and not rescore_error)
    return IndependentCheck(frozen_rows, passed, registration_digest, frozen_digest,
                            len(published), score)
