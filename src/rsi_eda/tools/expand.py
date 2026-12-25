"""R06: look further where a preview fell short, and stop when nothing new appears."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.core.geometry import Interval
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger, reserve
from rsi_eda.tools.preview import (
    SIDES,
    Blocker,
    Draft,
    Limits,
    Outcome,
    Parent,
    PreviewResult,
    Relation,
    Side,
    draft_digest,
    draft_identity,
    may_edit,
    preview,
    window_gap,
)

# What a full DRC does not settle for the Runtime; each needs its own evidence.
Condition = Literal["authorization", "protection", "integrity", "connectivity"]
CONDITIONS: tuple[Condition, ...] = (
    "authorization",
    "protection",
    "integrity",
    "connectivity",
)
ExitReason = Literal[
    "",
    "blocker",
    "no_progress",
    "budget",
    "candidate_changed",
    "queries_exhausted",
    "failed",
]
Page = Literal["objects", "relations"]

# One page of each kind, as §8.1 sets it for DAC26.
_PAGE_OBJECTS = 12
_PAGE_RELATIONS = 256


@dataclass(frozen=True)
class Query:
    """One targeted look: how to fill one gap the preview reported.

    A ``reaches_window_<side>`` gap is filled by looking ``reach_dbu``
    farther out on that side. A truncation gap is filled by turning one page
    of objects or one page of relations.
    """

    gap: str
    reach_dbu: int = 0

    def __post_init__(self) -> None:
        if self.page is not None:
            if self.reach_dbu != 0:
                raise ValueError(
                    f"{self.gap} is filled by paging, not by looking farther"
                )
        elif self.side is not None:
            if type(self.reach_dbu) is not int or self.reach_dbu <= 0:
                raise ValueError(
                    f"looking farther for {self.gap} needs a positive reach"
                )
        else:
            raise ValueError(f"no query fills the gap {self.gap}")

    @property
    def side(self) -> Side | None:
        """The side to look farther out on, if this is a window gap."""
        return next((side for side in SIDES if window_gap(side) == self.gap), None)

    @property
    def page(self) -> Page | None:
        """The kind of page this query turns, if it pages."""
        if self.gap == "objects_truncated":
            return "objects"
        if self.gap == "relations_truncated":
            return "relations"
        return None

    def limits(self, view: Limits) -> Limits:
        """The view after this look: one side farther out, or one page further."""
        if self.side is not None:
            return view.widened(self.side, self.reach_dbu)
        if self.page == "objects":
            return replace(view, objects=view.objects + _PAGE_OBJECTS)
        return replace(view, relations=view.relations + _PAGE_RELATIONS)


@dataclass(frozen=True)
class Budget:
    """What one expansion may use, booked in the task's own ledger.

    Every round is one explicit preview charged to the ``preview`` quota. A
    candidate may be sent for a formal check only while the ``drc`` quota can
    still afford one. ``reach_dbu`` caps how far all rounds together may look
    beyond the first window; an expansion always starts from the first
    preview's view, so the cap holds for each call.
    """

    ledger: Ledger
    charge: Charge
    reach_dbu: int

    def __post_init__(self) -> None:
        if type(self.reach_dbu) is not int or self.reach_dbu < 0:
            raise ValueError("reach_dbu must be a nonnegative integer")


@dataclass(frozen=True)
class Candidate:
    """The candidate an expansion works on, locked with its first preview.

    The view it was previewed with is the one kept in ``first.limits``.
    ``settled`` names the conditions the Runtime has settled with the
    backend's own evidence. The expansion takes its word for them and settles
    none of them itself.
    """

    parent: Parent
    draft: Draft
    first: PreviewResult
    settled: frozenset[Condition] = frozenset()

    def __post_init__(self) -> None:
        unknown = sorted(self.settled - set(CONDITIONS))
        if unknown:
            raise ValueError(f"unknown condition: {', '.join(unknown)}")


@dataclass(frozen=True)
class Round:
    """One look: what it served, the view it used, what it added and left open.

    ``cursor`` is where paging stood after the look, as the objects and the
    relations examined. ``layers`` are the layers of everything the look
    added, whether or not it formed a relation.
    """

    gap: str
    side: Side | None
    reach_dbu: int
    limits: Limits
    cursor: tuple[int, int]
    layers: tuple[tuple[int, int], ...]
    objects_added: tuple[str, ...]
    ranges_added: tuple[Interval, ...]
    relations_added: tuple[Relation, ...]
    gaps_left: tuple[str, ...]


@dataclass(frozen=True)
class Observation:
    """What an expansion ended with. It is no G2 decision.

    ``exit_reason`` says what stopped the looking: a hard obstacle, a round
    that added nothing, the budget, a candidate other than the one previewed,
    queries that ran out with gaps left, or a tool that failed. ``gaps`` are
    the observation gaps still open; ``unsettled`` the conditions still
    without their own evidence. ``formal_checks`` is how many formal checks
    the conclusion relies on: none once the candidate is out or a tool
    failed, one when gaps remain for a full DRC to cover. It is never a
    reservation; the caller books the check when it sends the candidate.
    ``editable`` is what may be edited among the shapes looked at. A formal
    DRC that finds a new location is still rejected by G2.
    """

    kind: Literal["expansion"]
    outcome: Outcome
    reason: str
    exit_reason: ExitReason
    gaps: tuple[str, ...]
    unsettled: tuple[Condition, ...]
    blockers: tuple[Blocker, ...]
    rounds: tuple[Round, ...]
    formal_checks: int
    limits: Limits | None
    parent_digest: str
    revision: str
    draft_digest: str
    editable: tuple[str, ...]


def _locked(candidate: Candidate) -> bool:
    """Whether the preview was computed from exactly this parent and draft.

    The parent's label and the content of its shapes must both be the ones
    the preview saw. The draft's identity covers the parent it is bound to,
    its revision, its bounds and its shapes.
    """
    first = candidate.first
    return (
        first.parent_digest == candidate.parent.digest == candidate.draft.parent_digest
        and first.parent_objects_digest == draft_digest(candidate.parent.objects)
        and first.draft_digest == draft_identity(candidate.draft)
    )


def _editable(candidate: Candidate, seen: PreviewResult) -> tuple[str, ...]:
    """What may be edited among the shapes a preview looked at.

    Looking farther only adds shapes that were seen. None of them becomes
    editable by being seen.
    """
    watched = {change.object_id for change in seen.changes} | set(seen.objects)
    return tuple(
        sorted(
            name
            for name in watched
            if name in candidate.draft.objects
            and may_edit(candidate.draft.objects[name])
        )
    )


def _request(
    budget: Budget, candidate: Candidate, view: Limits, query: Query, number: int
) -> Charge:
    """The ledger identity of one round: whose candidate, which round, which view.

    A round sent again with the same content keeps its identity; one with
    another view or another candidate gets another.
    """
    return replace(
        budget.charge,
        resource="preview",
        purpose=f"expand:{query.gap}",
        input_digest=view.digest,
        event_id=(
            f"{budget.charge.event_id}:{candidate.first.draft_digest[:12]}"
            f"#{number}:{view.digest[:12]}"
        ),
    )


def _round(
    query: Query,
    view: Limits,
    candidate: Candidate,
    wider: PreviewResult,
    known_objects: set[str],
    known_relations: set[Relation],
) -> Round:
    added_objects = tuple(
        name for name in wider.objects if name not in known_objects
    )
    added_relations = tuple(
        relation for relation in wider.relations if relation not in known_relations
    )
    layers: set[tuple[int, int]] = set()
    ranges: set[Interval] = set()
    for name in added_objects:
        shape = candidate.draft.objects.get(name)
        if shape is None:
            shape = candidate.parent.objects.get(name)
        if shape is not None:
            layers.add((shape.layer, shape.datatype))
    for relation in added_relations:
        shapes = (
            candidate.draft.objects
            if relation.position == "new"
            else candidate.parent.objects
        )
        neighbor = shapes.get(relation.neighbor)
        if neighbor is not None:
            layers.add((neighbor.layer, neighbor.datatype))
        if relation.over is not None:
            ranges.add(relation.over)
    return Round(
        gap=query.gap,
        side=query.side,
        reach_dbu=query.reach_dbu,
        limits=view,
        cursor=(wider.objects_examined, wider.relations_examined),
        layers=tuple(sorted(layers)),
        objects_added=added_objects,
        ranges_added=tuple(sorted(ranges, key=lambda span: (span.lo, span.hi))),
        relations_added=added_relations,
        gaps_left=wider.gaps,
    )


def expand(
    candidate: Candidate, queries: Sequence[Query], budget: Budget
) -> Observation:
    """Fill the gaps a preview reported, on the same candidate, within a budget.

    Only a query for a gap the preview reports is run. Each round looks again
    at the same parent and draft, one side farther out or one page further,
    and is booked as one explicit preview. The candidate is never edited
    here. Once a hard obstacle is seen for sure, or a round fails to fill its
    gap, the looking stops.
    """
    settled = tuple(
        condition for condition in CONDITIONS if condition not in candidate.settled
    )
    draft_digest_now = draft_identity(candidate.draft)

    def observation(
        seen: PreviewResult | None,
        outcome: Outcome,
        reason: str,
        exit_reason: ExitReason,
        rounds: tuple[Round, ...],
        formal_checks: int,
    ) -> Observation:
        """The result. ``seen`` is the preview the evidence comes from, if any."""
        return Observation(
            kind="expansion",
            outcome=outcome,
            reason=reason,
            exit_reason=exit_reason,
            gaps=() if seen is None else seen.gaps,
            unsettled=settled,
            blockers=() if seen is None else seen.blockers,
            rounds=rounds,
            formal_checks=formal_checks,
            limits=None if seen is None else seen.limits,
            parent_digest=candidate.draft.parent_digest,
            revision=candidate.draft.revision,
            draft_digest=draft_digest_now,
            editable=() if seen is None else _editable(candidate, seen),
        )

    current = candidate.first
    if not _locked(candidate):
        # The preview is about another candidate. None of its evidence carries.
        return observation(
            None,
            "INSUFFICIENT",
            "the candidate changed after the preview",
            "candidate_changed",
            (),
            0,
        )

    limits = current.limits
    known_objects = set(current.objects)
    known_relations = set(current.relations)
    rounds: list[Round] = []
    exit_reason: ExitReason = "blocker" if current.blockers else ""
    reason = ""
    looked = 0
    for query in queries:
        if exit_reason == "blocker":
            break
        if query.gap not in current.gaps:
            # Nothing to fill: the query is neither run nor booked.
            continue
        if query.reach_dbu and looked + query.reach_dbu > budget.reach_dbu:
            exit_reason = "budget"
            break
        view = query.limits(limits)
        number = len(rounds) + 1
        try:
            permit = reserve(
                budget.ledger, _request(budget, candidate, view, query, number)
            )
        except BudgetExhausted:
            exit_reason = "budget"
            break
        try:
            wider = permit.start(
                lambda timeout: preview(candidate.parent, candidate.draft, view)
            )
        except BudgetExhausted:
            # The task ran out of time between reserving the round and
            # launching it. The ledger holds it as cancelled, uncharged.
            exit_reason = "budget"
            break
        except Exception as exc:
            # A tool that broke says nothing about the geometry. Report the
            # stage; the ledger already holds the round as charged, not started.
            exit_reason = "failed"
            reason = f"preview failed in round {number}: {type(exc).__name__}: {exc}"
            break
        try:
            permit.complete()
        except BudgetExhausted as exc:
            # The look itself ran past the deadline; the ledger holds it as failed.
            exit_reason = "failed"
            reason = f"preview ran out of time in round {number}: {exc}"
            break
        round_ = _round(query, view, candidate, wider, known_objects, known_relations)
        rounds.append(round_)
        known_objects.update(round_.objects_added)
        known_relations.update(round_.relations_added)
        current = wider
        limits = view
        looked += query.reach_dbu
        if wider.blockers:
            exit_reason = "blocker"
        elif not round_.objects_added and not round_.relations_added:
            if query.gap in wider.gaps:
                exit_reason = "no_progress"
                break
    if not exit_reason and current.gaps:
        exit_reason = "queries_exhausted"

    # Every gap a preview reports is within what a full DRC covers. The four
    # conditions are not: each still open keeps the candidate back. A
    # candidate that is out, or a tool that failed, relies on no formal check.
    formal_checks = (
        0 if exit_reason == "failed" or current.blockers else int(bool(current.gaps))
    )
    if exit_reason == "failed":
        outcome: Outcome = "INSUFFICIENT"
    elif current.blockers:
        outcome = "LOCAL_BLOCKER"
        reason = current.reason
    elif settled:
        outcome = "INSUFFICIENT"
    elif not formal_checks:
        outcome = "READY_TO_VERIFY"
    elif budget.ledger.balance("drc").remaining >= formal_checks:
        outcome = "READY_TO_VERIFY"
    else:
        outcome = "INSUFFICIENT"
    if outcome == "INSUFFICIENT" and exit_reason != "failed":
        reason = "observation incomplete"
    return observation(
        current, outcome, reason, exit_reason, tuple(rounds), formal_checks
    )
