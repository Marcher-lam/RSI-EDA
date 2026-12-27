"""Independent formal revalidation: hits, exclusions, isolation and frozen pins."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class IndependentCase:
    name: str
    retain: bool
    old_hit: bool
    new_hit: bool
    new_excluded: bool
    observed: bool
    isolated: bool
    family: str = ""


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
    published_count: int = 0
    rescore: str = "not_applicable"


def check_independent(cases: tuple[IndependentCase, ...], *,
                      registration_digest: str, frozen_digest: str,
                      published: tuple[str, ...],
                      touched_families: tuple[str, ...] = (),
                      rescore: Callable[[tuple[IndependentRow, ...]], str] | None = None
                      ) -> IndependentCheck:
    """Revalidate independent tasks without touching any tool or archive.

    The registration digest must equal the frozen one, publication events must
    be unique (at most one pair publication), retained cases must hit old and
    new bindings, excluded cases must hit old and be excluded from new, and
    every case must be observed and drawn from an untouched family.
    """
    binder = ""
    if not registration_digest or registration_digest != frozen_digest:
        binder = "registration digest changed"
    publication = ""
    if not published:
        publication = ""
    elif len(set(published)) != len(published):
        publication = "duplicate publication"
    elif len(published) > 1:
        publication = "duplicate publication"
    seen: set[str] = set()
    rows: list[IndependentRow] = []
    for case in cases:
        reason = ""
        if not case.name.strip() or case.name in seen:
            reason = "duplicate or empty case name"
        elif publication:
            reason = publication
        elif binder:
            reason = binder
        elif not case.observed:
            reason = "observations incomplete"
        elif not case.isolated or (case.family and case.family in touched_families):
            reason = "not independent"
        elif case.retain:
            if not (case.old_hit and case.new_hit and not case.new_excluded):
                reason = "scope not reproduced"
        elif not (case.old_hit and case.new_excluded and not case.new_hit):
            reason = "scope not reproduced"
        seen.add(case.name)
        hit = case.new_hit if case.retain else case.new_excluded
        rows.append(IndependentRow(case.name, case.retain, hit,
                                   case.new_excluded and not case.retain, reason))
    frozen_rows = tuple(rows)
    score = "not_applicable"
    if rescore is not None:
        score = rescore(frozen_rows)
    passed = (bool(frozen_rows) and {row.keep for row in frozen_rows} == {True, False}
              and not any(row.reason for row in frozen_rows)
              and not publication and not binder)
    return IndependentCheck(frozen_rows, passed, registration_digest,
                            len(published), score)
