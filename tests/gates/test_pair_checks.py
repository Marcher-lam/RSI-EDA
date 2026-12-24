from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.pair_checks import CheckEvidence, Endpoint, inspect_pair
from rsi_eda.physical.pair_gds import PairLayout, round_trip
from rsi_eda.runtime.draft import Move, translate
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    PairCase,
    PairProfile,
    PairSpec,
    Task,
    resolve,
)


def original_case() -> PairCase:
    return resolve(
        PairSpec(
            task=Task(
                run_id="m08",
                batch_id="batch",
                task_id="pair",
                revision=1,
                family_id="family",
                root_seed=8,
            ),
            profile=PairProfile(
                cell_id="pair",
                template_version="pair-v1",
                sampler_version="declared-v1",
                source="synthetic",
                source_license="test",
                material_digest="ab" * 32,
                grid=Grid(dbu_pm=500, step=2, origin_x=1, origin_y=0, rounding="exact"),
                rule_bundle="test",
                top="TOP",
                layer=17,
                datatype=2,
                rule="TEST.SPACE",
                tolerance_dbu=0,
                grant=Grant(
                    owner="TOP",
                    definition="rect",
                    layer=17,
                    datatype=2,
                    action="translate_x",
                    placements=("right_route",),
                ),
                partitions=("net-a", "net-b"),
                bounds=Rect(-1, 0, 41, 14),
                max_dx=8,
                budget=Budget(max_actions=1, max_drc=1, timeout_s=30),
                allowed_incidental=(),
            ),
            left=Rect(1, 0, 9, 10),
            right=Rect(23, 2, 33, 12),
            move_role="right_route",
            dx=-4,
            target_id="spacing",
            window=Rect(7, 2, 21, 10),
            interval=Interval(2, 10),
            min_count=1,
            max_count=1,
        )
    )


ENDPOINTS = (
    Endpoint("left_route", 1, 0),
    Endpoint("left_route", 9, 10),
    Endpoint("right_route", 23, 4),
    Endpoint("right_route", 27, 10),
)


def layout(
    left: Rect = Rect(1, 0, 9, 10), right: Rect = Rect(21, 2, 31, 12)
) -> PairLayout:
    return PairLayout("TOP", 0.0005, 17, 2, {"left_route": left, "right_route": right})


def test_preserved_pair(tmp_path: Path) -> None:
    original = original_case()
    draft = translate(original, Move(role="right_route", dx=2))
    assert draft.geometry.right == Rect(21, 2, 31, 12)
    bound = round_trip(
        layout(draft.geometry.left, draft.geometry.right), tmp_path / "pair.gds"
    )

    checks = inspect_pair(original, bound.layout, endpoints=ENDPOINTS)

    assert checks.status == "PASSED"
    for item in (
        checks.objects,
        checks.authorization,
        checks.protection,
        checks.reachability,
        checks.partitions,
        checks.no_shorts,
    ):
        assert item.status == "PASSED"
        assert item.details
    assert checks.components == (("left_route",), ("right_route",))
    assert checks.parent_digest == draft.parent_digest
    assert checks.candidate == bound.layout
    assert checks.endpoints == ENDPOINTS
    assert bound.sha256 == sha256(bound.path.read_bytes()).hexdigest()
    assert original.initial.right == Rect(19, 2, 29, 12)

    # Same geometry from another task revision must not reuse the parent binding.
    reissued = replace(original, task=replace(original.task, revision=2))
    other = inspect_pair(reissued, bound.layout, endpoints=ENDPOINTS)
    assert other.status == "PASSED"
    assert other.parent_digest != checks.parent_digest


# Each negative is written as a real GDS and checked from its readback, even
# when the geometry was not produced by the authorized draft editor.
@pytest.mark.parametrize(
    ("candidate", "endpoints", "field", "status"),
    [
        pytest.param(
            layout(right=Rect(9, 2, 19, 12)),
            ENDPOINTS,
            "partitions",
            "REJECTED",
            id="edge-short",
        ),
        pytest.param(
            layout(right=Rect(9, 10, 19, 20)),
            ENDPOINTS,
            "no_shorts",
            "REJECTED",
            id="corner-short",
        ),
        pytest.param(
            layout(right=Rect(7, 2, 17, 12)),
            ENDPOINTS,
            "no_shorts",
            "REJECTED",
            id="overlap-short",
        ),
        pytest.param(
            layout(right=Rect(25, 2, 35, 12)),
            ENDPOINTS,
            "reachability",
            "REJECTED",
            id="endpoint-detached",
        ),
        pytest.param(
            replace(
                layout(),
                objects={
                    "left_route": Rect(1, 0, 9, 10),
                    "replacement": Rect(21, 2, 31, 12),
                },
            ),
            ENDPOINTS,
            "objects",
            "REJECTED",
            id="object-disappeared",
        ),
        pytest.param(
            layout(left=Rect(3, 0, 11, 10)),
            ENDPOINTS,
            "protection",
            "REJECTED",
            id="protected-left",
        ),
        pytest.param(
            layout(right=Rect(21, 2, 33, 12)),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="reshaped",
        ),
        pytest.param(
            layout(right=Rect(21, 4, 31, 14)),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="vertical-move",
        ),
        pytest.param(
            layout(right=Rect(33, 2, 43, 12)),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="out-of-bounds",
        ),
        pytest.param(
            layout(right=Rect(29, 2, 39, 12)),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="cumulative-over-limit",
        ),
        pytest.param(
            layout(right=Rect(20, 2, 30, 12)),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="off-grid",
        ),
        pytest.param(
            replace(layout(), top_cell="OTHER"),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="wrong-top",
        ),
        pytest.param(
            replace(layout(), dbu=0.001),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="wrong-dbu",
        ),
        pytest.param(
            replace(layout(), layer=18),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="wrong-layer",
        ),
        pytest.param(
            replace(layout(), layer=18),
            ENDPOINTS,
            "protection",
            "REJECTED",
            id="protected-layer",
        ),
        pytest.param(
            replace(layout(), datatype=3),
            ENDPOINTS,
            "authorization",
            "REJECTED",
            id="wrong-datatype",
        ),
        pytest.param(
            replace(layout(), datatype=3),
            ENDPOINTS,
            "protection",
            "REJECTED",
            id="protected-datatype",
        ),
        pytest.param(
            layout(), None, "reachability", "UNVERIFIED", id="missing-endpoints"
        ),
        pytest.param(
            layout(),
            ENDPOINTS[:3] + (Endpoint("unknown", 27, 10),),
            "reachability",
            "UNVERIFIED",
            id="unknown-endpoint-role",
        ),
        pytest.param(
            layout(),
            ENDPOINTS[:3] + (Endpoint("right_route", cast(int, 27.0), 10),),
            "reachability",
            "UNVERIFIED",
            id="noninteger-endpoint",
        ),
        pytest.param(layout(), (), "reachability", "UNVERIFIED", id="empty-endpoints"),
        pytest.param(
            layout(),
            ENDPOINTS[:2],
            "reachability",
            "UNVERIFIED",
            id="missing-net-endpoints",
        ),
        pytest.param(
            layout(),
            ENDPOINTS[:3],
            "reachability",
            "UNVERIFIED",
            id="one-endpoint-only",
        ),
        pytest.param(
            layout(),
            ENDPOINTS[:3] + (ENDPOINTS[2],),
            "reachability",
            "UNVERIFIED",
            id="duplicate-endpoint",
        ),
        pytest.param(
            layout(),
            ENDPOINTS[:3] + (Endpoint("right_route", 35, 4),),
            "reachability",
            "UNVERIFIED",
            id="endpoint-not-in-original",
        ),
        pytest.param(
            layout(right=Rect(9, 2, 19, 12)),
            None,
            "no_shorts",
            "REJECTED",
            id="short-and-missing-evidence",
        ),
        pytest.param(
            layout(right=Rect(25, 2, 35, 12)),
            ENDPOINTS[:3],
            "reachability",
            "REJECTED",
            id="detached-and-incomplete-evidence",
        ),
    ],
)
def test_broken_pair(
    tmp_path: Path,
    candidate: PairLayout,
    endpoints: tuple[Endpoint, ...] | None,
    field: str,
    status: str,
) -> None:
    original = original_case()
    bound = round_trip(candidate, tmp_path / "broken.gds")

    checks = inspect_pair(original, bound.layout, endpoints=endpoints)

    assert checks.status == status
    items: dict[str, CheckEvidence] = {
        "objects": checks.objects,
        "authorization": checks.authorization,
        "protection": checks.protection,
        "reachability": checks.reachability,
        "partitions": checks.partitions,
        "no_shorts": checks.no_shorts,
    }
    item = items[field]
    assert item.status == status
    assert item.details
    assert checks.candidate == bound.layout
    assert original.initial.right == Rect(19, 2, 29, 12)
    if endpoints is None:
        assert checks.reachability.status == "UNVERIFIED"


@pytest.mark.parametrize("move_right", [False, True])
def test_added_protection(tmp_path: Path, move_right: bool) -> None:
    original = original_case()
    original = replace(original, fixed_roles=("left_route", "right_route"))
    candidate = layout() if move_right else layout(right=original.initial.right)
    bound = round_trip(candidate, tmp_path / "protected.gds")
    checks = inspect_pair(original, bound.layout, endpoints=ENDPOINTS)
    expected = "REJECTED" if move_right else "PASSED"
    assert checks.protection.status == expected
    assert checks.status == expected


@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param(replace(layout(), dbu=0.001), id="dbu"),
        pytest.param(replace(layout(), layer=18), id="layer"),
        pytest.param(replace(layout(), datatype=3), id="datatype"),
        pytest.param(replace(layout(), top_cell="OTHER"), id="top-cell"),
    ],
)
def test_unbound_endpoint_coordinates(tmp_path: Path, candidate: PairLayout) -> None:
    bound = round_trip(candidate, tmp_path / "unbound.gds")

    checks = inspect_pair(original_case(), bound.layout, endpoints=ENDPOINTS)

    assert checks.status == "REJECTED"
    assert checks.authorization.status == "REJECTED"
    assert checks.reachability.status == "UNVERIFIED"
    assert checks.reachability.details
