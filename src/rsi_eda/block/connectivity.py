"""D07: compare routing partitions by source identity across shared placements."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.block.placement import project_shapes
from rsi_eda.block.script import ScriptIndex

Source = tuple[str, str, str]

_DEFAULT_METALS: tuple[int, ...] = (19, 20, 30, 40, 50, 60, 70, 80, 90)
_DEFAULT_VIAS: tuple[int, ...] = (21, 25, 35, 45, 55, 65, 75, 85, 95)
_VIA_LINKS: dict[int, tuple[int, int]] = {
    21: (19, 20),
    25: (20, 30),
    35: (30, 40),
    45: (40, 50),
    55: (50, 60),
    65: (60, 70),
    75: (70, 80),
    85: (80, 90),
    95: (90, 96),
}


@dataclass(frozen=True)
class RouteShape:
    layer: int
    datatype: int
    points: tuple[tuple[int, int], ...]
    source: Source


@dataclass(frozen=True)
class RouteLayout:
    shapes: tuple[RouteShape, ...]


@dataclass(frozen=True)
class Endpoint:
    layer: int
    points: tuple[tuple[int, int], ...]
    pin: bool = False


@dataclass(frozen=True)
class Extraction:
    metals: tuple[int, ...] = _DEFAULT_METALS
    vias: tuple[int, ...] = _DEFAULT_VIAS
    endpoints: tuple[Endpoint, ...] = ()
    lvs_evidence: str | None = None
    require_lvs: bool = True
    extra_scope: tuple[str, ...] = ()


@dataclass(frozen=True)
class Short:
    components: tuple[tuple[Source, ...], ...]
    sources: tuple[Source, ...]
    instances: tuple[str, ...]


@dataclass(frozen=True)
class Split:
    reference: tuple[Source, ...]
    parts: tuple[tuple[Source, ...], ...]


@dataclass(frozen=True)
class RouteCheck:
    status: Literal["PASSED", "REJECTED", "UNVERIFIED"]
    reason: str
    shorts: tuple[Short, ...]
    splits: tuple[Split, ...]
    missing_endpoints: tuple[str, ...]
    lvs: str
    commit_allowed: bool
    scope: tuple[int, ...]
    extra_scope: tuple[str, ...]


def route_layout(index: ScriptIndex) -> RouteLayout:
    """Project datatype-0 metals and V1-V9 vias with occurrence-qualified sources."""
    scope = set(_DEFAULT_METALS) | set(_DEFAULT_VIAS)
    shapes: list[RouteShape] = []
    for item in project_shapes(index):
        if item.datatype != 0 or item.layer not in scope:
            continue
        shapes.append(
            RouteShape(
                item.layer,
                item.datatype,
                item.vertices,
                (item.instance, item.cell, item.polygon),
            )
        )
    return RouteLayout(tuple(shapes))


def _bbox(points: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _touch(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _components(
    layout: RouteLayout, extraction: Extraction
) -> tuple[frozenset[Source], ...]:
    metals = set(extraction.metals)
    vias = set(extraction.vias)
    links = {
        via: pair
        for via, pair in _VIA_LINKS.items()
        if via in vias and pair[0] in metals and pair[1] in metals
    }
    active = [
        shape
        for shape in layout.shapes
        if shape.datatype == 0 and shape.layer in (metals | vias)
    ]
    boxes = [_bbox(shape.points) for shape in active]
    parent = list(range(len(active)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            if not _touch(boxes[i], boxes[j]):
                continue
            left, right = active[i], active[j]
            if left.layer == right.layer and left.layer in metals:
                union(i, j)
            elif left.layer in links and right.layer in links[left.layer]:
                union(i, j)
            elif right.layer in links and left.layer in links[right.layer]:
                union(i, j)
    groups: dict[int, set[Source]] = {}
    for i, shape in enumerate(active):
        groups.setdefault(find(i), set()).add(shape.source)
    return tuple(frozenset(group) for group in groups.values())


def _canonical(vertices: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not vertices:
        return vertices
    index = min(range(len(vertices)), key=lambda i: vertices[i])
    forward = vertices[index:] + vertices[:index]
    return min(forward, forward[:1] + tuple(reversed(forward[1:])))


def compare_routes(
    reference: RouteLayout, candidate: RouteLayout, extraction: Extraction
) -> RouteCheck:
    ref_components = _components(reference, extraction)
    cand_components = _components(candidate, extraction)
    ref_of = {
        src: idx for idx, comp in enumerate(ref_components) for src in comp
    }
    cand_of = {
        src: idx for idx, comp in enumerate(cand_components) for src in comp
    }
    shorts: list[Short] = []
    for comp in cand_components:
        ref_ids = sorted({ref_of[src] for src in comp if src in ref_of})
        if len(ref_ids) > 1:
            shorts.append(
                Short(
                    tuple(tuple(sorted(ref_components[i])) for i in ref_ids),
                    tuple(sorted(comp)),
                    tuple(sorted({src[0] for src in comp if src[0] != "top"})),
                )
            )
    splits: list[Split] = []
    for comp in ref_components:
        cand_ids = sorted({cand_of[src] for src in comp if src in cand_of})
        if len(cand_ids) > 1:
            splits.append(
                Split(
                    tuple(sorted(comp)),
                    tuple(tuple(sorted(cand_components[i])) for i in cand_ids),
                )
            )
    metals = set(extraction.metals)
    vias = set(extraction.vias)
    available = {
        (shape.layer, _canonical(shape.points))
        for shape in candidate.shapes
        if shape.datatype == 0 and shape.layer in (metals | vias)
    }
    missing_endpoints: list[str] = []
    for endpoint in extraction.endpoints:
        if (endpoint.layer, _canonical(endpoint.points)) not in available:
            missing_endpoints.append(f"layer {endpoint.layer} {endpoint.points}")
    lvs = (
        "not_required"
        if not extraction.require_lvs
        else (
            "declared"
            if extraction.lvs_evidence and extraction.lvs_evidence.strip()
            else "missing"
        )
    )
    if shorts or splits:
        status: Literal["PASSED", "REJECTED", "UNVERIFIED"] = "REJECTED"
        reason = "new short" if shorts else "partition split"
    elif missing_endpoints or lvs == "missing":
        status = "UNVERIFIED"
        reasons = []
        if missing_endpoints:
            reasons.append("missing endpoint")
        if lvs == "missing":
            reasons.append("missing lvs evidence")
        reason = "; ".join(reasons)
    else:
        status = "PASSED"
        reason = "partitions unchanged"
    scope = tuple(sorted(set(extraction.metals) | set(extraction.vias)))
    return RouteCheck(
        status,
        reason,
        tuple(shorts),
        tuple(splits),
        tuple(missing_endpoints),
        lvs,
        status == "PASSED",
        scope,
        extraction.extra_scope,
    )
