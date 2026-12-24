"""M15 contract for draft revision history, invalidation and cumulative limits."""

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import (
    DraftState,
    EditOperation,
    EditRejected,
    revise,
    start,
)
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


def _case(*, max_dx: int = 8) -> PairCase:
    profile = PairProfile(
        cell_id="pair",
        template_version="pair-v1",
        sampler_version="declared-v1",
        source="synthetic",
        source_license="test",
        material_digest="ab" * 32,
        grid=Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"),
        rule_bundle="fixture",
        top="TOP",
        layer=17,
        datatype=2,
        rule="TEST.SPACE",
        tolerance_dbu=0,
        grant=Grant(
            owner="TOP", definition="rect", layer=17, datatype=2,
            action="translate_x", placements=("right_route",),
        ),
        partitions=("net-a", "net-b"),
        bounds=Rect(0, 0, 40, 20),
        max_dx=max_dx,
        budget=Budget(max_actions=1, max_drc=1, timeout_s=30),
        allowed_incidental=(),
    )
    spec = PairSpec(
        task=Task(
            run_id="run", batch_id="batch", task_id="task",
            revision=1, family_id="family", root_seed=45,
        ),
        profile=profile,
        left=Rect(0, 0, 10, 12),
        right=Rect(20, 2, 32, 14),
        move_role="right_route",
        dx=-6,
        target_id="spacing",
        window=Rect(10, 2, 14, 12),
        interval=Interval(3, 11),
        min_count=1,
        max_count=1,
    )
    return resolve(spec)


def _permit(state: DraftState) -> Verification:
    return Verification(
        status="VERIFIED",
        reason="",
        parent_digest=state.accepted_digest,
        revision=state.revision,
        candidate_digest="a" * 64,
    )


def test_undo_reset() -> None:
    origin = _case()
    initial = start(origin, xor_limit_dbu2=200)
    assert initial.geometry == origin.initial
    assert initial.geometry.right == Rect(14, 2, 26, 14)
    assert initial.history == () and initial.actions == ()
    assert initial.sequence == 0
    assert initial.log == () and initial.rejections == ()
    assert initial.permits(_permit(initial))

    one = revise(initial, EditOperation(kind="apply", move=Move(role="right_route", dx=2)))
    assert one.geometry == Pair(Rect(0, 0, 10, 12), Rect(16, 2, 28, 14))
    assert one.history == (Move(role="right_route", dx=2),)
    assert one.actions == one.history
    assert one.log == ("apply:right_route:2",)
    assert one.sequence == 1 and one.revision != initial.revision
    assert one.accepted_digest == initial.accepted_digest
    assert one.permits(_permit(one))
    assert not one.permits(_permit(initial))

    two = revise(one, EditOperation(kind="apply", move=Move(role="right_route", dx=1)))
    assert two.geometry == Pair(Rect(0, 0, 10, 12), Rect(17, 2, 29, 14))
    assert two.sequence == 2
    assert two.permits(_permit(two))

    undone = revise(two, EditOperation(kind="undo"))
    assert undone.geometry == one.geometry
    assert undone.history == (Move(role="right_route", dx=2),)
    assert undone.actions == (
        Move(role="right_route", dx=2), Move(role="right_route", dx=1),
    )
    assert undone.log == ("apply:right_route:2", "apply:right_route:1", "undo")
    assert undone.sequence == 3
    assert undone.revision != two.revision and undone.revision != one.revision
    assert not undone.permits(_permit(two))
    assert not undone.permits(_permit(one))
    assert undone.permits(_permit(undone))
    assert origin.initial.right == Rect(14, 2, 26, 14)

    reset = revise(undone, EditOperation(kind="reset"))
    assert reset.geometry == origin.initial
    assert reset.history == () and reset.actions == undone.actions
    assert reset.log[-1] == "reset"
    assert reset.sequence == 4
    assert reset.revision != initial.revision
    assert reset.accepted_digest == initial.accepted_digest
    assert not reset.permits(_permit(initial))
    assert reset.permits(_permit(reset))

    with pytest.raises(ValueError):
        revise(reset, EditOperation(kind="undo"))

    back = revise(one, EditOperation(kind="undo"))
    assert back.geometry == origin.initial and back.history == ()
    assert back.actions == one.actions
    assert back.revision != initial.revision
    assert not back.permits(_permit(initial))
    assert back.permits(_permit(back))

    with pytest.raises(ValueError):
        start(origin, xor_limit_dbu2=-1)


def test_cumulative() -> None:
    origin = _case(max_dx=8)
    initial = start(origin, xor_limit_dbu2=60)
    one = revise(
        initial, EditOperation(kind="apply", move=Move(role="right_route", dx=2))
    )
    assert one.geometry.right == Rect(16, 2, 28, 14)
    with pytest.raises(EditRejected, match="cumulative XOR") as caught:
        revise(one, EditOperation(kind="apply", move=Move(role="right_route", dx=2)))
    rejected = caught.value.state
    assert rejected.geometry == one.geometry
    assert rejected.revision == one.revision and rejected.sequence == one.sequence
    assert rejected.log == one.log and rejected.actions == one.actions
    assert rejected.rejections == ("apply: cumulative XOR exceeds limit",)
    assert one.geometry == Pair(Rect(0, 0, 10, 12), Rect(16, 2, 28, 14))

    wide = start(origin, xor_limit_dbu2=1000)
    step = revise(wide, EditOperation(kind="apply", move=Move(role="right_route", dx=5)))
    assert step.geometry.right == Rect(19, 2, 31, 14)
    with pytest.raises(EditRejected, match="cumulative displacement") as caught_step:
        revise(step, EditOperation(kind="apply", move=Move(role="right_route", dx=5)))
    assert caught_step.value.state.geometry == step.geometry
    assert caught_step.value.state.rejections == (
        "apply: cumulative displacement exceeds max_dx",
    )
    assert step.geometry.right == Rect(19, 2, 31, 14)

    old_permit = _permit(step)
    assert step.permits(old_permit)
    accepted = revise(step, EditOperation(kind="reparent", geometry=step.geometry))
    assert accepted.accepted_parent == step.geometry
    assert accepted.geometry == step.geometry
    assert accepted.history == ()
    assert accepted.actions == step.actions
    assert accepted.accepted_digest != step.accepted_digest
    assert accepted.sequence == step.sequence + 1
    assert accepted.revision != step.revision
    assert accepted.log == step.log + ("reparent",)
    assert not accepted.permits(old_permit)
    assert accepted.permits(_permit(accepted))
    with pytest.raises(EditRejected, match="cumulative displacement"):
        revise(accepted, EditOperation(kind="apply", move=Move(role="right_route", dx=4)))

    with pytest.raises(EditRejected, match="cumulative displacement"):
        revise(
            step,
            EditOperation(
                kind="reparent",
                geometry=Pair(Rect(0, 0, 10, 12), Rect(23, 2, 35, 14)),
            ),
        )
    with pytest.raises(EditRejected, match="protected geometry"):
        revise(
            step,
            EditOperation(
                kind="reparent",
                geometry=Pair(Rect(1, 0, 11, 12), Rect(19, 2, 31, 14)),
            ),
        )
    with pytest.raises(EditRejected, match="deformed geometry"):
        revise(
            step,
            EditOperation(
                kind="reparent",
                geometry=Pair(Rect(0, 0, 10, 12), Rect(19, 2, 33, 14)),
            ),
        )
