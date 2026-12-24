from copy import deepcopy
from dataclasses import replace
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.runtime.draft import Move, translate
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    Pair,
    PairCase,
    PairProfile,
    PairSpec,
    Task,
    resolve,
)

# SHA-256 of the sorted JSON for this unmodified case, checked with shasum.
PARENT_DIGEST = "bd3f4b5fcb42e1e97d5ca5346b7dea3b449390e3c7727f687dfd76ea909fead4"


def parent_case(*, revision: int = 7, max_dx: int = 12) -> PairCase:
    profile = PairProfile(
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
        partitions=("a", "b"),
        bounds=Rect(-1, 0, 31, 14),
        max_dx=max_dx,
        budget=Budget(max_actions=1, max_drc=1, timeout_s=30),
        allowed_incidental=(),
    )
    spec = PairSpec(
        task=Task(
            run_id="run",
            batch_id="batch",
            task_id="task",
            revision=revision,
            family_id="family",
            root_seed=45,
        ),
        profile=profile,
        left=Rect(1, 0, 9, 10),
        right=Rect(23, 2, 29, 12),
        move_role="right_route",
        dx=-4,
        target_id="spacing",
        window=Rect(7, 2, 21, 10),
        interval=Interval(2, 10),
        min_count=1,
        max_count=1,
    )
    return resolve(spec)


def test_draft_only() -> None:
    parent = parent_case()
    original = deepcopy(parent)
    edit = Move(role="right_route", dx=2)

    draft = translate(parent, edit)

    assert parent == original
    assert parent.task.revision == 7
    assert parent.profile.material_digest == "ab" * 32
    assert parent.baseline.right == Rect(23, 2, 29, 12)
    assert parent.initial.right == Rect(19, 2, 25, 12)
    assert draft.geometry == Pair(Rect(1, 0, 9, 10), Rect(21, 2, 27, 12))
    assert draft.edit == edit
    assert draft.grant == original.profile.grant
    assert draft.affected == Rect(19, 2, 27, 12)
    assert draft.parent_digest == PARENT_DIGEST
    assert draft.revision != draft.parent_digest
    replay = translate(original, edit)
    assert replay == draft
    assert replay.revision == draft.revision
    reissued = translate(parent_case(revision=8), edit)
    assert reissued.geometry == draft.geometry
    assert reissued.parent_digest != draft.parent_digest
    assert reissued.revision != draft.revision

    # A separate draft may move left, or reach the registered upper bound.
    other = translate(parent, Move(role="right_route", dx=-8))
    assert other.parent_digest == draft.parent_digest
    assert other.revision != draft.revision
    assert other.geometry.right == Rect(11, 2, 17, 12)
    assert other.affected == Rect(11, 2, 25, 12)
    edge = translate(parent, Move(role="right_route", dx=6))
    assert edge.geometry.right == Rect(25, 2, 31, 12)
    at_limit = translate(parent_case(max_dx=8), Move(role="right_route", dx=-8))
    assert at_limit.geometry == other.geometry
    assert draft.geometry.right == Rect(21, 2, 27, 12)
    assert parent == original


PARENT = parent_case()
LIMITED = parent_case(max_dx=4)
MOVE = Move(role="right_route", dx=2)
PROFILE = PARENT.profile
GRANT = PROFILE.grant


def with_grant(grant: Grant) -> PairCase:
    return replace(PARENT, profile=replace(PROFILE, grant=grant))


@pytest.mark.parametrize(
    ("parent", "edit"),
    [
        pytest.param(PARENT, replace(MOVE, role="left_route"), id="fixed-left"),
        pytest.param(PARENT, replace(MOVE, action="delete"), id="delete"),
        # Changing only the right edge by -6 would collapse the 6 DBU width.
        pytest.param(
            PARENT, Move(role="right_route", dx=-6, action="move_right_edge"), id="zero-area"
        ),
        pytest.param(PARENT, replace(MOVE, dx=8), id="outside-bounds"),
        pytest.param(PARENT, cast(Move, "print(42)"), id="script"),
        pytest.param(PARENT, replace(MOVE, role="other"), id="unknown-role"),
        pytest.param(
            replace(PARENT, fixed_roles=("left_route", "right_route")),
            MOVE,
            id="extra-protection",
        ),
        pytest.param(with_grant(replace(GRANT, owner="CHILD")), MOVE, id="owner"),
        pytest.param(with_grant(replace(GRANT, definition="path")), MOVE, id="definition"),
        pytest.param(with_grant(replace(GRANT, layer=25)), MOVE, id="layer"),
        pytest.param(with_grant(replace(GRANT, datatype=3)), MOVE, id="datatype"),
        pytest.param(with_grant(replace(GRANT, action="delete")), MOVE, id="action"),
        pytest.param(with_grant(replace(GRANT, placements=())), MOVE, id="no-placement"),
        pytest.param(
            with_grant(replace(GRANT, placements=("left_route",))), MOVE, id="wrong-placement"
        ),
        pytest.param(
            with_grant(replace(GRANT, placements=("right_route", "shared"))),
            MOVE,
            id="extra-placement",
        ),
        pytest.param(
            with_grant(replace(GRANT, placements=("left_route",))),
            replace(MOVE, role="left_route"),
            id="cannot-grant-left",
        ),
        pytest.param(
            with_grant(replace(GRANT, layer=cast(int, 17.0))), MOVE, id="noninteger-layer"
        ),
        pytest.param(
            replace(PARENT, target=replace(PARENT.target, layer=25)), MOVE, id="target-layer"
        ),
        pytest.param(
            replace(PARENT, target=replace(PARENT.target, datatype=3)),
            MOVE,
            id="target-datatype",
        ),
        pytest.param(
            replace(
                PARENT,
                target=replace(PARENT.target, object_roles=("right_route", "left_route")),
            ),
            MOVE,
            id="reversed-roles",
        ),
        pytest.param(PARENT, replace(MOVE, dx=0), id="no-op"),
        pytest.param(PARENT, replace(MOVE, dx=1), id="off-grid"),
        pytest.param(PARENT, replace(MOVE, dx=cast(int, 2.0)), id="float"),
        pytest.param(PARENT, replace(MOVE, dx=True), id="boolean"),
        pytest.param(PARENT, replace(MOVE, dx=-10), id="touch"),
        pytest.param(PARENT, replace(MOVE, dx=-12), id="overlap"),
        pytest.param(LIMITED, replace(MOVE, dx=6), id="over-limit-inside-bounds"),
        pytest.param(LIMITED, replace(MOVE, dx=-6), id="over-limit-negative"),
        pytest.param(
            replace(
                PARENT, profile=replace(PROFILE, budget=replace(PROFILE.budget, max_actions=0))
            ),
            MOVE,
            id="no-actions",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, grid=replace(PROFILE.grid, step=0))),
            MOVE,
            id="invalid-grid",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, grid=replace(PROFILE.grid, origin_x=0))),
            MOVE,
            id="wrong-grid-phase",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, max_dx=cast(int, float("nan")))),
            MOVE,
            id="invalid-limit",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, template_version="other")),
            MOVE,
            id="unknown-template",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, bounds=Rect(-1, 0, 23, 14))),
            replace(MOVE, dx=-2),
            id="start-outside-bounds",
        ),
        pytest.param(
            replace(PARENT, profile=replace(PROFILE, bounds=Rect(11, 0, 31, 14))),
            MOVE,
            id="left-outside-bounds",
        ),
    ],
)
def test_protected_side(parent: PairCase, edit: Move) -> None:
    original = deepcopy(parent)
    with pytest.raises(ValueError):
        translate(parent, edit)
    assert parent == original
