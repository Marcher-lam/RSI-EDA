from dataclasses import replace

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    Incidental,
    PairCase,
    PairProfile,
    PairSpec,
    Task,
    resolve,
)
from rsi_eda.synthetic.signature import GridPolicy, SceneRegistry, signature


def pair_at(x: int, y: int, name: str = "original", *, revision: int = 1) -> PairCase:
    """Independent spacing example. All spatial constraints move with the pair."""
    profile = PairProfile(
        cell_id=name,
        template_version="pair-v1",
        sampler_version="declared-v1",
        source="synthetic",
        source_license="development",
        material_digest="aa" * 32,
        grid=Grid(dbu_pm=500, step=1, origin_x=0, origin_y=-1, rounding="exact"),
        rule_bundle="test-deck",
        top=name,
        layer=17,
        datatype=2,
        rule="TEST.SPACE",
        tolerance_dbu=0,
        grant=Grant(
            owner=name,
            definition="rect",
            layer=17,
            datatype=2,
            action="translate_x",
            placements=("right_route",),
        ),
        partitions=(f"{name}-a", f"{name}-b"),
        bounds=Rect(x - 4, y - 2, x + 32, y + 14),
        max_dx=6,
        budget=Budget(max_actions=1, max_drc=3, timeout_s=60),
        allowed_incidental=(
            Incidental(
                rule="TEST.OTHER",
                region=Rect(x + 16, y + 2, x + 18, y + 4),
                min_count=0,
                max_count=1,
                must_clear=True,
            ),
        ),
    )
    spec = PairSpec(
        task=Task(
            run_id="run",
            batch_id="batch",
            task_id=name,
            revision=revision,
            family_id="master",
            root_seed=42,
        ),
        profile=profile,
        left=Rect(x, y, x + 8, y + 10),
        right=Rect(x + 16, y + 2, x + 24, y + 12),
        move_role="right_route",
        dx=-4,
        target_id=f"target-{name}",
        window=Rect(x + 6, y + 2, x + 14, y + 10),
        interval=Interval(y + 4, y + 8),
        min_count=1,
        max_count=1,
    )
    return resolve(spec)


ORIGINAL = pair_at(2, -3)
OTHER_TASK = pair_at(2, -3, "other")
PROFILE = ORIGINAL.profile
TARGET = ORIGINAL.target
INVARIANT = GridPolicy(rule_bundle="test-deck", x_period=1, y_period=1)


@pytest.mark.parametrize(
    "copy",
    [
        pytest.param(pair_at(2, -3, "renamed"), id="temporary-names"),
        pytest.param(pair_at(-7, 10, revision=2), id="translation"),
        pytest.param(
            replace(
                OTHER_TASK,
                task=replace(OTHER_TASK.task, family_id="other-master"),
                profile=replace(OTHER_TASK.profile, material_digest="bb" * 32),
            ),
            id="independent-material-identity",
        ),
    ],
)
def test_renamed_pair(copy: PairCase) -> None:
    key = signature(ORIGINAL, INVARIANT)
    assert signature(copy, INVARIANT) == key

    registry = SceneRegistry()
    sent: list[PairCase] = []

    def submit(scene: PairCase) -> None:
        # At the materialization boundary the generation must already be recorded.
        assert registry.records[-1].task == scene.task
        sent.append(scene)

    first = registry.screen(
        ORIGINAL, INVARIANT, attempt_id=1, event_id="first", generation_cost=3,
        on_unique=submit,
    )
    second = registry.screen(
        copy, INVARIANT, attempt_id=1, event_id="second", generation_cost=7,
        on_unique=submit,
    )

    assert sent == [ORIGINAL]
    assert (first.status, second.status) == ("UNIQUE", "REJECTED")
    assert registry.records == (first, second)
    assert {entry.key for entry in registry.records} == {key}
    assert [entry.generation_cost for entry in registry.records] == [3, 7]
    assert (second.task, second.event_id) == (copy.task, "second")
    assert second.timestamp.utcoffset() is not None
    assert (first.task.task_id, first.task.revision) != (
        second.task.task_id, second.task.revision,
    )
    assert first.attempt_id == second.attempt_id == 1


def test_translation_alone() -> None:
    assert signature(pair_at(-7, 10), INVARIANT) == signature(ORIGINAL, INVARIANT)


@pytest.mark.parametrize("cost", [-1, True])
def test_invalid_generation_cost(cost: int) -> None:
    registry = SceneRegistry()
    sent: list[PairCase] = []
    with pytest.raises(ValueError, match="generation_cost"):
        registry.screen(
            ORIGINAL, INVARIANT, attempt_id=1, event_id="invalid", generation_cost=cost,
            on_unique=sent.append,
        )
    assert not sent
    assert not registry.records


@pytest.mark.parametrize(
    ("attempt_id", "event_id", "field"),
    [
        (1, "", "event_id"),
        (1, "  ", "event_id"),
        (-1, "invalid", "attempt_id"),
        (True, "invalid", "attempt_id"),
    ],
)
def test_missing_generation_identity(
    attempt_id: int, event_id: str, field: str,
) -> None:
    registry = SceneRegistry()
    sent: list[PairCase] = []
    with pytest.raises(ValueError, match=field):
        registry.screen(
            ORIGINAL, INVARIANT, attempt_id=attempt_id, event_id=event_id,
            generation_cost=3, on_unique=sent.append,
        )
    assert not sent
    assert not registry.records


@pytest.mark.parametrize(
    ("x_period", "y_period", "copy", "equivalent"),
    [
        pytest.param(1, 4, pair_at(2, -2), False, id="y-plus-one"),
        pytest.param(3, 1, pair_at(3, -3), False, id="x-plus-one"),
        pytest.param(1, 4, pair_at(3, -3), True, id="irrelevant-axis"),
        pytest.param(3, 4, pair_at(-1, 1), True, id="whole-periods"),
        pytest.param(
            3, 4, replace(ORIGINAL, fixed_roles=("right_route",)), False,
            id="protection",
        ),
    ],
)
def test_phase_shift(
    x_period: int, y_period: int, copy: PairCase, equivalent: bool,
) -> None:
    grid = GridPolicy(rule_bundle="test-deck", x_period=x_period, y_period=y_period)
    assert ORIGINAL.task.family_id == copy.task.family_id == "master"
    assert (signature(ORIGINAL, grid) == signature(copy, grid)) is equivalent


@pytest.mark.parametrize(
    ("bundle", "x_period", "y_period", "field"),
    [
        ("other-deck", 1, 1, "rule_bundle"),
        ("test-deck", 0, 1, "x_period"),
        ("test-deck", 1, -2, "y_period"),
        ("test-deck", True, 1, "x_period"),
    ],
)
def test_unknown_grid(
    bundle: str, x_period: int, y_period: int, field: str,
) -> None:
    with pytest.raises(ValueError, match=field):
        grid = GridPolicy(rule_bundle=bundle, x_period=x_period, y_period=y_period)
        signature(ORIGINAL, grid)


@pytest.mark.parametrize(
    "profile",
    [
        pytest.param(replace(PROFILE, max_dx=5), id="edit-limit"),
        pytest.param(
            replace(PROFILE, budget=replace(PROFILE.budget, max_actions=2)), id="actions",
        ),
        pytest.param(
            replace(PROFILE, grid=replace(PROFILE.grid, step=2)), id="edit-step",
        ),
        pytest.param(replace(PROFILE, partitions=("a", "a")), id="net-topology"),
        pytest.param(
            replace(PROFILE, grant=replace(PROFILE.grant, placements=("left_route",))),
            id="edit-permission",
        ),
        pytest.param(replace(PROFILE, bounds=Rect(-2, -5, 33, 11)), id="relative-bounds"),
        pytest.param(
            replace(PROFILE, grid=replace(PROFILE.grid, dbu_pm=1000)), id="dbu",
        ),
    ],
)
def test_edit_constraints(profile: PairProfile) -> None:
    changed = replace(ORIGINAL, profile=profile)
    assert signature(changed, INVARIANT) != signature(ORIGINAL, INVARIANT)


def test_unbound_grant() -> None:
    profile = replace(PROFILE, grant=replace(PROFILE.grant, owner="elsewhere"))
    with pytest.raises(ValueError, match="grant.owner"):
        signature(replace(ORIGINAL, profile=profile), INVARIANT)


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(
            replace(ORIGINAL, initial=replace(ORIGINAL.initial, right=Rect(14, -1, 23, 9))),
            id="right-width",
        ),
        pytest.param(
            replace(ORIGINAL, target=replace(TARGET, window=Rect(9, -1, 17, 7))),
            id="relative-target-window",
        ),
        pytest.param(
            replace(ORIGINAL, target=replace(TARGET, interval=Interval(2, 6))),
            id="relative-target-interval",
        ),
        pytest.param(
            replace(ORIGINAL, target=replace(TARGET, max_count=2)),
            id="target-count",
        ),
        pytest.param(
            replace(
                ORIGINAL,
                target=replace(
                    TARGET,
                    allowed_incidental=(
                        replace(TARGET.allowed_incidental[0], region=Rect(19, -1, 21, 1)),
                    ),
                ),
            ),
            id="relative-incidental",
        ),
    ],
)
def test_relative_scene(changed: PairCase) -> None:
    assert signature(changed, INVARIANT) != signature(ORIGINAL, INVARIANT)


def pair_with_incidentals(
    entries: tuple[Incidental, ...], *, task_id: str = "original",
) -> PairCase:
    spec = PairSpec(
        task=replace(ORIGINAL.task, task_id=task_id),
        profile=replace(PROFILE, allowed_incidental=entries),
        left=ORIGINAL.baseline.left,
        right=ORIGINAL.baseline.right,
        move_role="right_route",
        dx=ORIGINAL.dx,
        target_id=TARGET.target_id,
        window=TARGET.window,
        interval=TARGET.interval,
        min_count=TARGET.min_count,
        max_count=TARGET.max_count,
    )
    return resolve(spec)


INCIDENTAL_A = Incidental(
    rule="TEST.A", region=Rect(18, -1, 20, 1),
    min_count=0, max_count=1, must_clear=True,
)
INCIDENTAL_VARIANTS = [
    pytest.param(
        Incidental(
            rule="TEST.B", region=Rect(20, 1, 22, 3),
            min_count=0, max_count=2, must_clear=False,
        ),
        id="different-rules",
    ),
    pytest.param(replace(INCIDENTAL_A, rule="TEST.B"), id="rule"),
    pytest.param(replace(INCIDENTAL_A, region=Rect(17, -1, 20, 1)), id="x0"),
    pytest.param(replace(INCIDENTAL_A, region=Rect(18, -2, 20, 1)), id="y0"),
    pytest.param(replace(INCIDENTAL_A, region=Rect(18, -1, 21, 1)), id="x1"),
    pytest.param(replace(INCIDENTAL_A, region=Rect(18, -1, 20, 2)), id="y1"),
    pytest.param(replace(INCIDENTAL_A, min_count=1), id="min-count"),
    pytest.param(replace(INCIDENTAL_A, max_count=2), id="max-count"),
    pytest.param(replace(INCIDENTAL_A, must_clear=False), id="must-clear"),
]


@pytest.mark.parametrize("second_entry", INCIDENTAL_VARIANTS)
def test_incidental_order(second_entry: Incidental) -> None:
    original = pair_with_incidentals((INCIDENTAL_A, second_entry))
    copy = pair_with_incidentals((second_entry, INCIDENTAL_A), task_id="copy")
    assert original.initial == copy.initial

    registry = SceneRegistry()
    sent: list[PairCase] = []
    first = registry.screen(
        original, INVARIANT, attempt_id=1, event_id="first", generation_cost=3,
        on_unique=sent.append,
    )
    second = registry.screen(
        copy, INVARIANT, attempt_id=1, event_id="copy", generation_cost=7,
        on_unique=sent.append,
    )
    assert first.key == second.key
    assert (first.status, second.status) == ("UNIQUE", "REJECTED")
    assert sent == [original]
    assert registry.records == (first, second)
    assert [row.generation_cost for row in registry.records] == [3, 7]
    assert (second.task, second.event_id) == (copy.task, "copy")
    assert original.target.allowed_incidental == (INCIDENTAL_A, second_entry)
    assert copy.target.allowed_incidental == (second_entry, INCIDENTAL_A)
    assert original.profile.allowed_incidental == (INCIDENTAL_A, second_entry)
    assert copy.profile.allowed_incidental == (second_entry, INCIDENTAL_A)


@pytest.mark.parametrize("changed", INCIDENTAL_VARIANTS)
def test_incidental_semantics(changed: Incidental) -> None:
    original = pair_with_incidentals((INCIDENTAL_A,))
    different = pair_with_incidentals((changed,))
    assert signature(original, INVARIANT) != signature(different, INVARIANT)


def test_incidental_multiplicity() -> None:
    other = replace(INCIDENTAL_A, rule="TEST.B")
    original = pair_with_incidentals((INCIDENTAL_A, other, INCIDENTAL_A))
    reordered = pair_with_incidentals((other, INCIDENTAL_A, INCIDENTAL_A))
    reduced = pair_with_incidentals((other, INCIDENTAL_A))
    assert signature(original, INVARIANT) == signature(reordered, INVARIANT)
    assert signature(original, INVARIANT) != signature(reduced, INVARIANT)
