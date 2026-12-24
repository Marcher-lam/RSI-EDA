"""Hard checks for the registered, flat two-rectangle synthetic task."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal

from rsi_eda.core.geometry import Rect
from rsi_eda.physical.pair_gds import PairLayout
from rsi_eda.runtime.draft import Move, translate
from rsi_eda.synthetic.pair import PairCase

Status = Literal["PASSED", "REJECTED", "UNVERIFIED"]


@dataclass(frozen=True, slots=True)
class Endpoint:
    """A fixed, registered point in integer DBU, associated with one role."""

    role: str
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class CheckEvidence:
    status: Status
    details: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HardChecks:
    """Immutable observations bound to the full readback and original digest.

    Status is local to these hard checks, not G2 admission or a commit permit.
    The caller retains this record alongside the GDS byte binding and draft.
    """

    parent_digest: str
    candidate: PairLayout
    endpoints: tuple[Endpoint, ...] | None
    objects: CheckEvidence
    authorization: CheckEvidence
    protection: CheckEvidence
    reachability: CheckEvidence
    partitions: CheckEvidence
    no_shorts: CheckEvidence
    components: tuple[tuple[str, ...], ...]

    @property
    def status(self) -> Status:
        items = (
            self.objects,
            self.authorization,
            self.protection,
            self.reachability,
            self.partitions,
            self.no_shorts,
        )
        if any(item.status == "REJECTED" for item in items):
            return "REJECTED"
        if any(item.status == "UNVERIFIED" for item in items):
            return "UNVERIFIED"
        return "PASSED"


_ROLES = ("left_route", "right_route")


def _observed(passed: bool, detail: str) -> CheckEvidence:
    return CheckEvidence("PASSED" if passed else "REJECTED", (detail,))


def _contains(rect: Rect, endpoint: Endpoint) -> bool:
    return rect.x0 <= endpoint.x <= rect.x1 and rect.y0 <= endpoint.y <= rect.y1


def _touches(left: Rect, right: Rect) -> bool:
    # Conductive rectangles are closed: shared edges and corners also connect.
    return max(left.x0, right.x0) <= min(left.x1, right.x1) and max(
        left.y0, right.y0
    ) <= min(left.y1, right.y1)


def _registered_metadata(original: PairCase, candidate: PairLayout) -> bool:
    profile = original.profile
    return (candidate.top_cell, candidate.dbu, candidate.layer, candidate.datatype) == (
        profile.top,
        profile.grid.dbu_pm / 1_000_000,
        profile.layer,
        profile.datatype,
    )


def _authorization(original: PairCase, candidate: PairLayout) -> CheckEvidence:
    if not _registered_metadata(original, candidate):
        return _observed(
            False, "top cell, DBU or layer/datatype differs from registration"
        )
    right = candidate.objects["right_route"]
    dx = right.x0 - original.initial.right.x0
    if dx == 0:
        expected_left, expected_right = original.initial.left, original.initial.right
    else:
        try:
            draft = translate(original, Move(role="right_route", dx=dx))
        except ValueError as exc:
            return _observed(False, str(exc))
        expected_left, expected_right = draft.geometry.left, draft.geometry.right
    return _observed(
        candidate.objects == dict(zip(_ROLES, (expected_left, expected_right))),
        f"registered rigid translate_x dx={dx} DBU from original.initial",
    )


def _reachability(
    original: PairCase,
    candidate: PairLayout,
    endpoints: tuple[Endpoint, ...] | None,
) -> CheckEvidence:
    if not _registered_metadata(original, candidate):
        return CheckEvidence(
            "UNVERIFIED",
            ("fixed endpoint coordinate/layer binding differs from readback",),
        )
    reference = dict(zip(_ROLES, (original.initial.left, original.initial.right)))
    if not endpoints:
        return CheckEvidence("UNVERIFIED", ("missing fixed endpoint registration",))
    gaps: list[str] = []
    detached: list[str] = []
    registered: dict[str, set[tuple[int, int]]] = {role: set() for role in _ROLES}
    for point in endpoints:
        if (
            type(point) is not Endpoint
            or point.role not in reference
            or type(point.x) is not int
            or type(point.y) is not int
        ):
            gaps.append(f"invalid endpoint registration: {point!r}")
        elif not _contains(reference[point.role], point):
            gaps.append(f"endpoint not on original role: {point!r}")
        else:
            registered[point.role].add((point.x, point.y))
            if not _contains(candidate.objects[point.role], point):
                detached.append(f"fixed endpoint detached: {point!r}")
    for role, points in registered.items():
        if len(points) < 2:
            gaps.append(f"need two distinct fixed endpoints for {role}")
    # Keep observed violations even when another required observation is missing.
    if detached:
        return CheckEvidence("REJECTED", tuple(detached + gaps))
    if gaps:
        return CheckEvidence("UNVERIFIED", tuple(gaps))
    return CheckEvidence(
        "PASSED", (f"fixed endpoints on each solid rectangle: {endpoints!r}",)
    )


def inspect_pair(
    original: PairCase,
    candidate: PairLayout,
    *,
    endpoints: tuple[Endpoint, ...] | None = None,
) -> HardChecks:
    """Inspect M03 readback using the trusted original case and fixed endpoints.

    The original is the immutable repair origin (initial, never the clean
    baseline or a succession of draft parents). Endpoints come from Runtime
    registration, never from candidate geometry. Each net needs at least two
    distinct fixed points. Coordinates use closed rectangle boundaries.
    This is geometry evidence: the caller must retain BoundGds and bind its
    byte digest and the locked draft revision before physical acceptance.
    """
    parent_digest = sha256(
        json.dumps(asdict(original), sort_keys=True).encode()
    ).hexdigest()
    objects = _observed(
        set(candidate.objects) == set(_ROLES),
        f"readback roles: {tuple(sorted(candidate.objects))!r}",
    )
    unknown = CheckEvidence("UNVERIFIED", ("required role mapping unavailable",))
    authorization = protection = reachability = partitions = no_shorts = unknown
    components: tuple[tuple[str, ...], ...] = ()
    if objects.status == "PASSED":
        authorization = _authorization(original, candidate)
        protected = set(original.fixed_roles) | {"left_route"}
        reference = dict(zip(_ROLES, (original.initial.left, original.initial.right)))
        protection = _observed(
            _registered_metadata(original, candidate)
            and all(
                role in reference and candidate.objects[role] == reference[role]
                for role in protected
            ),
            f"protected geometry and top/DBU/layer/datatype compared exactly for: {tuple(sorted(protected))!r}",
        )
        reachability = _reachability(original, candidate, endpoints)
        connected = _touches(
            candidate.objects["left_route"], candidate.objects["right_route"]
        )
        components = (_ROLES,) if connected else (("left_route",), ("right_route",))
        nets = original.profile.partitions
        if len(nets) == 2 and all(nets) and nets[0] != nets[1]:
            partitions = _observed(
                not connected, f"required nets {nets!r}; components {components!r}"
            )
            no_shorts = _observed(not connected, f"cross-net contact={connected}")
        else:
            partitions = no_shorts = CheckEvidence(
                "UNVERIFIED", ("missing distinct net registration",)
            )
    return HardChecks(
        parent_digest,
        candidate,
        endpoints,
        objects,
        authorization,
        protection,
        reachability,
        partitions,
        no_shorts,
        components,
    )
