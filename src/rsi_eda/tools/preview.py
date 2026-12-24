"""R05: preview one change read-only before any formal check."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.measure import measure

Position = Literal["new", "original"]
Side = Literal["left", "right", "below", "above"]
# The sides of ``Limits.further``, in its order.
SIDES: tuple[Side, ...] = ("left", "right", "below", "above")


def window_gap(side: Side) -> str:
    """The gap left when a new place reaches the window edge on ``side``."""
    return f"reaches_window_{side}"


# Every gap a preview can report, named here and nowhere else.
GAPS: tuple[str, ...] = (
    "objects_truncated",
    "relations_truncated",
    "unmeasured_relations",
    *(window_gap(side) for side in SIDES),
)
Outcome = Literal["LOCAL_BLOCKER", "READY_TO_VERIFY", "INSUFFICIENT"]
BlockerKind = Literal[
    "removed",
    "added",
    "restamped",
    "not_editable",
    "deformed",
    "out_of_bounds",
    "protected_overlap",
    "spacing",
]


@dataclass(frozen=True)
class Parent:
    """The accepted parent: its digest and its shapes."""

    digest: str
    objects: Mapping[str, ObjectView]


@dataclass(frozen=True)
class Draft:
    """One isolated draft, bound to a parent, with a revision.

    Edit permission and protection live on each shape, as the parent records
    them; the preview reads them and changes nothing.
    """

    parent_digest: str
    revision: str
    objects: Mapping[str, ObjectView]
    bounds: Rect | None = None


@dataclass(frozen=True)
class Limits:
    """What one preview may look at, and the spacing its caller expects.

    ``min_spacing_dbu`` is that expectation, not a rule verdict: a relation
    below it at a new place is a local pre-check obstacle. ``further`` is how
    much farther to look on each side, as (left, right, below, above), on top
    of ``neighborhood_dbu``.
    """

    relations: int
    objects: int
    neighborhood_dbu: int = 200
    min_spacing_dbu: int | None = None
    further: tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        for name in ("relations", "objects", "neighborhood_dbu"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must not be negative")
        if self.min_spacing_dbu is not None and (
            type(self.min_spacing_dbu) is not int or self.min_spacing_dbu < 0
        ):
            raise ValueError("min_spacing_dbu must not be negative")
        if len(self.further) != 4 or any(
            type(reach) is not int or reach < 0 for reach in self.further
        ):
            raise ValueError("further must give four nonnegative reaches")

    def widened(self, side: Side, reach_dbu: int) -> "Limits":
        """The same limits, looking ``reach_dbu`` farther out on one side."""
        if side not in SIDES:
            raise ValueError(f"unknown side: {side}")
        if type(reach_dbu) is not int or reach_dbu < 0:
            raise ValueError("reach must be a nonnegative integer")
        further = list(self.further)
        further[SIDES.index(side)] += reach_dbu
        return replace(
            self, further=(further[0], further[1], further[2], further[3])
        )

    @property
    def digest(self) -> str:
        """Content identity of this view: two previews with one limits agree."""
        body = json.dumps(
            [
                self.relations,
                self.objects,
                self.neighborhood_dbu,
                self.min_spacing_dbu,
                list(self.further),
            ]
        ).encode()
        return sha256(body).hexdigest()


@dataclass(frozen=True)
class Change:
    """One object that differs between the parent and the draft."""

    object_id: str
    original: Rect | None
    new: Rect | None


@dataclass(frozen=True)
class Relation:
    """Spacing between a moved object at one of its places and a neighbour.

    ``over`` is the y range the gap holds over. ``gap`` is None when R04
    could not measure it, for instance for a polygon.
    """

    moved: str
    position: Position
    neighbor: str
    gap: int | None
    over: Interval | None


@dataclass(frozen=True)
class Blocker:
    """A hard obstacle the preview saw for sure, so the candidate is out."""

    kind: BlockerKind
    moved: str
    neighbor: str | None
    detail: str


@dataclass(frozen=True)
class Entry:
    """One line of the preview log. A preview never logs a formal decision."""

    event: str
    detail: str


@dataclass(frozen=True)
class PreviewResult:
    """What one preview saw. It is an explicit preview, never a formal check.

    ``outcome`` says whether a hard obstacle was seen for sure
    (LOCAL_BLOCKER), everything needed was seen (READY_TO_VERIFY), or the
    observation is incomplete (INSUFFICIENT). ``relations_total`` counts only
    the enumerated objects, so it is a lower bound while ``objects_complete``
    is False. ``truncated`` says only whether a limit cut something off.
    ``gaps`` names what is missing, each name from ``GAPS``: a
    ``reaches_window_<side>`` for each side on which a new place reaches or
    leaves the window of its original place, a limit that cut something off,
    or a relation that could not be measured. ``parent_digest`` and
    ``revision`` are the labels the caller gave. ``parent_objects_digest`` is
    the content of the parent's shapes, ``draft_digest`` the identity of the
    whole draft and ``limits`` the view, so a changed parent, a changed draft
    or a different view can be told from the one that was previewed.
    Nothing here is a DRC verdict.
    """

    kind: Literal["preview"]
    parent_digest: str
    parent_objects_digest: str
    revision: str
    draft_digest: str
    outcome: Outcome
    reason: str
    changes: tuple[Change, ...]
    windows: tuple[Rect, ...]
    objects: tuple[str, ...]
    relations: tuple[Relation, ...]
    relations_total: int
    relations_examined: int
    relations_complete: bool
    truncated_at: tuple[Position, ...]
    objects_total: int
    objects_examined: int
    objects_complete: bool
    truncated: bool
    gaps: tuple[str, ...]
    blockers: tuple[Blocker, ...]
    log: tuple[Entry, ...]
    limits: Limits


def draft_digest(objects: Mapping[str, ObjectView]) -> str:
    """Content identity of one set of shapes, independent of mapping order."""
    body = json.dumps(
        [
            [
                shape.object_id,
                shape.layer,
                shape.datatype,
                shape.bounds.x0,
                shape.bounds.y0,
                shape.bounds.x1,
                shape.bounds.y1,
                shape.source,
                shape.instance,
                shape.editable,
                shape.protected,
                shape.polygon,
            ]
            for shape in sorted(objects.values(), key=lambda shape: shape.object_id)
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return sha256(body).hexdigest()


def draft_identity(draft: Draft) -> str:
    """Content identity of a whole draft.

    It covers the parent it is bound to, its revision, its permitted bounds
    and its shapes, so a draft that changed in any of these is another draft.
    """
    bounds = draft.bounds
    frame = (
        None if bounds is None else [bounds.x0, bounds.y0, bounds.x1, bounds.y1]
    )
    body = json.dumps(
        [draft.parent_digest, draft.revision, frame, draft_digest(draft.objects)]
    ).encode()
    return sha256(body).hexdigest()


def may_edit(shape: ObjectView) -> bool:
    """Whether a shape may be edited: permitted, and not protected.

    This is the one place that decides it; a preview, an expansion and any
    later tool all ask here.
    """
    return shape.editable and not shape.protected


def _window(place: Rect, limits: Limits) -> Rect:
    """The neighbourhood looked at around one place."""
    left, right, below, above = limits.further
    reach = limits.neighborhood_dbu
    return Rect(
        place.x0 - reach - left,
        place.y0 - reach - below,
        place.x1 + reach + right,
        place.y1 + reach + above,
    )


def _overlaps(window: Rect, bounds: Rect) -> bool:
    return (
        window.x0 <= bounds.x1
        and bounds.x0 <= window.x1
        and window.y0 <= bounds.y1
        and bounds.y0 <= window.y1
    )


def _crosses(a: Rect, b: Rect) -> bool:
    """Whether two rectangles share area, not merely an edge."""
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _inside(region: Rect, bounds: Rect) -> bool:
    return (
        region.x0 <= bounds.x0
        and bounds.x1 <= region.x1
        and region.y0 <= bounds.y0
        and bounds.y1 <= region.y1
    )


def _check_names(view: Mapping[str, ObjectView], what: str) -> None:
    """The caller names shapes by key and reads them back by object id."""
    for name, shape in view.items():
        if shape.object_id != name:
            raise ValueError(f"{what} files a shape under another key than its object id")


def _changes(parent: Parent, draft: Draft) -> tuple[Change, ...]:
    changes: list[Change] = []
    for name in sorted(set(parent.objects) | set(draft.objects)):
        old = parent.objects.get(name)
        new = draft.objects.get(name)
        if old != new:
            changes.append(
                Change(
                    name,
                    old.bounds if old is not None else None,
                    new.bounds if new is not None else None,
                )
            )
    return tuple(changes)


def _gap(moved: ObjectView, place: Rect, neighbor: ObjectView) -> int | None:
    """Spacing between the moved object at one of its places and a neighbour.

    Measured by R04, with the shape of lower x on the left.
    """
    other = neighbor.bounds
    here = replace(moved, bounds=place)
    left, right = (here, neighbor) if place.x0 <= other.x0 else (neighbor, here)
    measured = measure(
        "spacing",
        {left.object_id: left, right.object_id: right},
        Interval(max(place.y0, other.y0), min(place.y1, other.y1)),
        ((left.object_id,), (right.object_id,)),
    )
    return measured.value if measured.decidable else None


def _object_blockers(
    parent: Parent, draft: Draft, changes: Sequence[Change]
) -> list[Blocker]:
    """Obstacles that need only the changed object and the shapes as given.

    Each holds on its own, whatever is still truncated. A protected shape is
    looked up among all shapes of the draft, moved or not, so moving it in
    the same draft cannot hide an overlap.
    """
    blockers: list[Blocker] = []
    for change in changes:
        name = change.object_id
        old = parent.objects.get(name)
        new = draft.objects.get(name)
        if new is None:
            blockers.append(
                Blocker("removed", name, None, f"{name} is missing from the draft")
            )
            continue
        if old is None:
            blockers.append(
                Blocker("added", name, None, f"{name} is not in the parent")
            )
            continue
        if replace(old, bounds=new.bounds) != new:
            blockers.append(
                Blocker("restamped", name, None, f"{name} changed more than its place")
            )
        if new.protected:
            blockers.append(Blocker("not_editable", name, None, f"{name} is protected"))
        elif not may_edit(new):
            blockers.append(
                Blocker("not_editable", name, None, f"{name} is not editable")
            )
        before, after = old.bounds, new.bounds
        if (before.x1 - before.x0, before.y1 - before.y0) != (
            after.x1 - after.x0,
            after.y1 - after.y0,
        ):
            blockers.append(Blocker("deformed", name, None, f"{name} changed size"))
        bounds = draft.bounds
        if bounds is not None and not _inside(bounds, after):
            blockers.append(
                Blocker(
                    "out_of_bounds",
                    name,
                    None,
                    f"new place of {name} leaves the permitted bounds",
                )
            )
        for other in draft.objects.values():
            if (
                other.protected
                and other.object_id != name
                and _crosses(after, other.bounds)
            ):
                blockers.append(
                    Blocker(
                        "protected_overlap",
                        name,
                        other.object_id,
                        f"new place overlaps {other.object_id}",
                    )
                )
    return blockers


def preview(parent: Parent, draft: Draft, limits: Limits) -> PreviewResult:
    """Look at one draft against its parent without touching either."""
    if draft.parent_digest != parent.digest:
        raise ValueError("the draft is not bound to this parent")
    _check_names(parent.objects, "the parent")
    _check_names(draft.objects, "the draft")
    changes = _changes(parent, draft)
    # The new place is looked at first: it is what this change is about, and
    # a cut must not eat it before the original place.
    views: tuple[tuple[Position, Mapping[str, ObjectView]], ...] = (
        ("new", draft.objects),
        ("original", parent.objects),
    )

    def place_of(change: Change, position: Position) -> Rect | None:
        return change.new if position == "new" else change.original

    near: dict[str, set[str]] = {change.object_id: set() for change in changes}
    windows: list[Rect] = []
    for change in changes:
        for position, view in views:
            place = place_of(change, position)
            if place is None:
                continue
            window = _window(place, limits)
            windows.append(window)
            near[change.object_id].update(
                name
                for name, shape in view.items()
                if name != change.object_id and _overlaps(window, shape.bounds)
            )
    neighbors = sorted(set().union(*near.values()))
    examined = tuple(neighbors[: limits.objects])
    looked = set(examined)

    relations: list[Relation] = []
    for change in changes:
        for position, view in views:
            place = place_of(change, position)
            if place is None:
                continue
            moved = view[change.object_id]
            window = _window(place, limits)
            for name in sorted(near[change.object_id]):
                neighbor = view.get(name)
                if name not in looked or neighbor is None:
                    continue
                if (neighbor.layer, neighbor.datatype) != (moved.layer, moved.datatype):
                    continue
                if not _overlaps(window, neighbor.bounds):
                    continue
                low = max(place.y0, neighbor.bounds.y0)
                high = min(place.y1, neighbor.bounds.y1)
                if low >= high:
                    # Stacked shapes are not a horizontal spacing relation.
                    continue
                relations.append(
                    Relation(
                        moved.object_id,
                        position,
                        name,
                        _gap(moved, place, neighbor),
                        Interval(low, high),
                    )
                )
    shown = tuple(relations[: limits.relations])
    objects_complete = len(examined) == len(neighbors)
    relations_complete = len(shown) == len(relations)
    gaps: list[str] = []
    if not objects_complete:
        gaps.append("objects_truncated")
    if not relations_complete:
        gaps.append("relations_truncated")
    if any(relation.gap is None for relation in shown):
        gaps.append("unmeasured_relations")
    # The window around the original place is the one recorded before the
    # edit. A new place that reaches its edge leaves what was looked at. The
    # gap is reported once per side, however many objects reached it.
    reached: set[Side] = set()
    for change in changes:
        if change.original is None or change.new is None:
            continue
        initial = _window(change.original, limits)
        edges: tuple[tuple[Side, bool], ...] = (
            ("left", change.new.x0 <= initial.x0),
            ("right", change.new.x1 >= initial.x1),
            ("below", change.new.y0 <= initial.y0),
            ("above", change.new.y1 >= initial.y1),
        )
        reached.update(side for side, touches in edges if touches)
    gaps.extend(window_gap(side) for side in sorted(reached))

    blockers = _object_blockers(parent, draft, changes)
    if limits.min_spacing_dbu is not None:
        for relation in shown:
            if (
                relation.position == "new"
                and relation.gap is not None
                and relation.gap < limits.min_spacing_dbu
            ):
                blockers.append(
                    Blocker(
                        "spacing",
                        relation.moved,
                        relation.neighbor,
                        f"gap {relation.gap} at the new place is below "
                        f"{limits.min_spacing_dbu}",
                    )
                )
    outcome: Outcome = (
        "LOCAL_BLOCKER"
        if blockers
        else "INSUFFICIENT"
        if gaps
        else "READY_TO_VERIFY"
    )
    reason = blockers[0].detail if blockers else "observation incomplete" if gaps else ""
    log = (
        Entry("changes", ", ".join(change.object_id for change in changes)),
        Entry("objects", f"{len(examined)} of {len(neighbors)} enumerated"),
        Entry("relations", f"{len(shown)} of {len(relations)} examined"),
        *(Entry("blocker", blocker.detail) for blocker in blockers),
        Entry("outcome", outcome),
    )
    return PreviewResult(
        kind="preview",
        parent_digest=draft.parent_digest,
        parent_objects_digest=draft_digest(parent.objects),
        revision=draft.revision,
        draft_digest=draft_identity(draft),
        outcome=outcome,
        reason=reason,
        changes=changes,
        windows=tuple(windows),
        objects=examined,
        relations=shown,
        relations_total=len(relations),
        relations_examined=len(shown),
        relations_complete=relations_complete,
        truncated_at=tuple(
            dict.fromkeys(relation.position for relation in relations[len(shown) :])
        ),
        objects_total=len(neighbors),
        objects_examined=len(examined),
        objects_complete=objects_complete,
        truncated=not (objects_complete and relations_complete),
        gaps=tuple(gaps),
        blockers=tuple(blockers),
        log=log,
        limits=limits,
    )
