import re
from dataclasses import replace
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect, gap
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    Incidental,
    PairProfile,
    PairSpec,
    Task,
    resolve,
)


def declaration() -> PairSpec:
    # Synthetic DBU values, independent of any deck or physical threshold.
    return PairSpec(
        task=Task(
            run_id="run-8",
            batch_id="batch-3",
            task_id="task-12",
            revision=2,
            family_id="family-4",
            root_seed=73,
        ),
        profile=PairProfile(
            cell_id="spacing-flat",
            template_version="pair-v1",
            sampler_version="declared-v1",
            source="synthetic",
            source_license="development",
            material_digest="ab" * 32,
            grid=Grid(dbu_pm=500, step=2, origin_x=1, origin_y=-2, rounding="exact"),
            rule_bundle="test-bundle",
            top="TEST_TOP",
            layer=17,
            datatype=2,
            rule="TEST.SPACE",
            tolerance_dbu=0,
            grant=Grant(
                owner="TEST_TOP",
                definition="rect",
                layer=17,
                datatype=2,
                action="translate_x",
                placements=("right_route",),
            ),
            partitions=("net-a", "net-b"),
            bounds=Rect(-5, -4, 51, 22),
            max_dx=10,
            budget=Budget(max_actions=1, max_drc=3, timeout_s=60),
            allowed_incidental=(),
        ),
        left=Rect(1, 0, 13, 16),
        right=Rect(23, 4, 39, 20),
        move_role="right_route",
        dx=-6,
        target_id="t-4",
        window=Rect(11, 2, 21, 18),
        interval=Interval(6, 14),
        min_count=1,
        max_count=2,
    )


TASK = declaration()["task"]
PROFILE = declaration()["profile"]
INCIDENTAL_ENTRY = Incidental(
    rule="TEST.OTHER",
    region=Rect(25, 6, 35, 10),
    min_count=0,
    max_count=1,
    must_clear=True,
)


def test_one_delta() -> None:
    spec = declaration()
    case = resolve(spec)
    assert case == resolve(declaration())
    assert spec == declaration()
    assert case.task == spec["task"]
    assert case.profile == spec["profile"]
    assert case.sample_seed == 0x3F68798124C430E6
    assert case.dx == -6
    assert case.baseline.left == case.initial.left == Rect(1, 0, 13, 16)
    assert case.baseline.right == Rect(23, 4, 39, 20)
    assert case.initial.right == Rect(17, 4, 33, 20)

    target = case.target
    assert (target.target_id, target.rule, target.layer, target.datatype) == (
        "t-4",
        "TEST.SPACE",
        17,
        2,
    )
    assert target.object_roles == ("left_route", "right_route")
    assert target.window == Rect(11, 2, 21, 18)
    assert target.interval == Interval(6, 14)
    assert (target.relation, target.axis) == ("spacing", "y")
    assert gap(case.baseline.left, case.baseline.right, target.interval) == 10
    assert gap(case.initial.left, case.initial.right, target.interval) == 4
    assert (target.expect, target.min_count, target.max_count) == ("violation", 1, 2)
    assert target.match_policy == "unique_pair_and_window_v1"
    assert target.tolerance_dbu == 0
    assert target.allowed_incidental == ()
    assert target.completion == "remove_bound_markers"
    assert case.fixed_roles == ("left_route",)
    assert case.check_scope == "full"
    assert (case.solvability, case.acceptance) == ("open", "target_strict")
    assert (case.snapshot, case.read_policy, case.retest_revisions) == ("empty", "read_only", ())

    # A different revision can widen the gap and carry a registered exception.
    spec["profile"] = replace(
        spec["profile"], allowed_incidental=(INCIDENTAL_ENTRY,), tolerance_dbu=2
    )
    spec["task"] = replace(spec["task"], revision=3)
    spec["dx"] = 4
    spec["window"] = Rect(11, 0, 31, 20)
    spec["interval"] = Interval(4, 16)
    spec["max_count"] = 1
    wider = resolve(spec)
    assert wider.sample_seed == 0x57C3C0E124188FB8
    assert wider.baseline == case.baseline
    assert wider.initial.left == case.initial.left
    assert wider.initial.right == Rect(27, 4, 43, 20)
    assert wider.target == replace(
        target,
        window=Rect(11, 0, 31, 20),
        interval=Interval(4, 16),
        max_count=1,
        allowed_incidental=(INCIDENTAL_ENTRY,),
        tolerance_dbu=2,
    )


def with_grid(grid: Grid) -> dict[str, PairProfile]:
    return {"profile": replace(PROFILE, grid=grid)}


def with_grant(grant: Grant) -> dict[str, PairProfile]:
    return {"profile": replace(PROFILE, grant=grant)}


def with_incidental(item: Incidental) -> dict[str, PairProfile]:
    return {"profile": replace(PROFILE, allowed_incidental=(item,))}


@pytest.mark.parametrize(
    ("field", "changes"),
    [
        pytest.param("dx", {"dx": -5}, id="off-grid-delta"),
        pytest.param("min_count", {}, id="missing-lower-bound"),
        pytest.param("max_count", {}, id="missing-upper-bound"),
        pytest.param("move_role", {"move_role": "left_route"}, id="fixed-side"),
        pytest.param("script_path", {"script_path": "/tmp/generate.py"}, id="script"),
        pytest.param("grid.step", with_grid(replace(PROFILE.grid, step=0)), id="unknown-grid"),
        pytest.param("grid.dbu_pm", with_grid(replace(PROFILE.grid, dbu_pm=-1)), id="invalid-unit"),
        pytest.param(
            "grid.origin_x", with_grid(replace(PROFILE.grid, origin_x=True)), id="bool-origin"
        ),
        pytest.param(
            "grid.rounding", with_grid(replace(PROFILE.grid, rounding="round")), id="rounding"
        ),
        pytest.param("dx", {"dx": 0}, id="no-change"),
        pytest.param("dx", {"dx": -6.0}, id="float-delta"),
        pytest.param("dx", {"dx": True}, id="bool-delta"),
        pytest.param("left.x1", {"left": Rect(1, 0, 12, 16)}, id="left-grid"),
        pytest.param("right.y0", {"right": Rect(23, 3, 39, 20)}, id="right-grid"),
        pytest.param("window.x0", {"window": Rect(10, 2, 21, 18)}, id="window-grid"),
        pytest.param("interval.hi", {"interval": Interval(6, 15)}, id="interval-grid"),
        pytest.param("interval", {"interval": Interval(2, 14)}, id="outside-projection"),
        pytest.param("right", {"right": Rect(11, 4, 25, 20)}, id="baseline-overlap"),
        pytest.param("dx", {"dx": -10}, id="initial-contact"),
        pytest.param("dx", {"dx": 12}, id="move-limit"),
        pytest.param("left", {"left": Rect(-7, 0, 13, 16)}, id="outside-bounds"),
        pytest.param("dx", {"right": Rect(23, 4, 49, 20), "dx": 4}, id="shift-out"),
        pytest.param(
            "template_version",
            {"profile": replace(PROFILE, template_version="free")},
            id="template",
        ),
        pytest.param(
            "sampler_version", {"profile": replace(PROFILE, sampler_version="other")}, id="sampler"
        ),
        pytest.param(
            "grant", {"profile": replace(PROFILE, grant=cast(Grant, None))}, id="missing-grant"
        ),
        pytest.param(
            "grant.owner", with_grant(replace(PROFILE.grant, owner="SUB")), id="wrong-owner"
        ),
        pytest.param(
            "grant.definition",
            with_grant(replace(PROFILE.grant, definition="cell")),
            id="wrong-kind",
        ),
        pytest.param("grant.layer", with_grant(replace(PROFILE.grant, layer=18)), id="wrong-layer"),
        pytest.param(
            "grant.datatype", with_grant(replace(PROFILE.grant, datatype=1)), id="wrong-datatype"
        ),
        pytest.param(
            "grant.action",
            with_grant(replace(PROFILE.grant, action="translate_y")),
            id="wrong-axis",
        ),
        pytest.param(
            "grant.placements", with_grant(replace(PROFILE.grant, placements=())), id="no-placement"
        ),
        pytest.param(
            "grant.placements",
            with_grant(replace(PROFILE.grant, placements=("left_route", "right_route"))),
            id="grant-includes-fixed",
        ),
        pytest.param("min_count", {"min_count": 0}, id="zero-count"),
        pytest.param("max_count", {"max_count": True}, id="bool-count"),
        pytest.param("max_count", {"min_count": 3}, id="reversed-counts"),
        pytest.param("target_id", {"target_id": "scripts/run.py"}, id="script-in-id"),
        pytest.param(
            "rule_bundle",
            {"profile": replace(PROFILE, rule_bundle="deck.drc/other")},
            id="external",
        ),
        pytest.param("rule", {"profile": replace(PROFILE, rule="")}, id="missing-rule"),
        pytest.param(
            "partitions", {"profile": replace(PROFILE, partitions=("a", "a"))}, id="same-net"
        ),
        pytest.param(
            "budget.max_drc",
            {"profile": replace(PROFILE, budget=replace(PROFILE.budget, max_drc=0))},
            id="no-budget",
        ),
        pytest.param(
            "allowed_incidental",
            {"profile": replace(PROFILE, allowed_incidental=cast(tuple[Incidental, ...], None))},
            id="no-list",
        ),
        pytest.param(
            "tolerance_dbu",
            {"profile": replace(PROFILE, tolerance_dbu=-1)},
            id="negative-tolerance",
        ),
        pytest.param("max_dx", {"profile": replace(PROFILE, max_dx=-1)}, id="negative-cap"),
        pytest.param(
            "source_license", {"profile": replace(PROFILE, source_license="")}, id="no-license"
        ),
        pytest.param(
            "material_digest", {"profile": replace(PROFILE, material_digest="")}, id="no-digest"
        ),
        pytest.param("task.revision", {"task": replace(TASK, revision=-1)}, id="negative-revision"),
        pytest.param("profile", {"profile": {"script": "foo.py"}}, id="unregistered-profile"),
        pytest.param("interval", {"interval": None}, id="missing-span"),
        pytest.param("right", {"right": None}, id="missing-object"),
        pytest.param("grid", {"profile": replace(PROFILE, grid=cast(Grid, None))}, id="no-grid"),
        pytest.param(
            "allowed_incidental[0]",
            {"profile": replace(PROFILE, allowed_incidental=(cast(Incidental, "run.py"),))},
            id="untyped-exception",
        ),
        pytest.param(
            "allowed_incidental[0].rule",
            with_incidental(replace(INCIDENTAL_ENTRY, rule="")),
            id="missing-exception-rule",
        ),
        pytest.param(
            "allowed_incidental[0].region.x1",
            with_incidental(replace(INCIDENTAL_ENTRY, region=Rect(25, 6, 34, 10))),
            id="exception-region",
        ),
        pytest.param(
            "allowed_incidental[0].max_count",
            with_incidental(replace(INCIDENTAL_ENTRY, min_count=2)),
            id="exception-count",
        ),
        pytest.param(
            "allowed_incidental[0].must_clear",
            with_incidental(replace(INCIDENTAL_ENTRY, must_clear=cast(bool, None))),
            id="exception-completion",
        ),
        pytest.param("target_id", {"target_id": "generate.py"}, id="script-filename"),
        pytest.param(
            "material_digest",
            {"profile": replace(PROFILE, material_digest="unknown")},
            id="bad-digest",
        ),
        pytest.param("dy", {"dy": 2}, id="second-axis"),
        pytest.param(
            "budget.max_actions",
            {"profile": replace(PROFILE, budget=replace(PROFILE.budget, max_actions=0))},
            id="no-actions",
        ),
        pytest.param("task.root_seed", {"task": replace(TASK, root_seed=False)}, id="bool-seed"),
        pytest.param("grid.step", with_grid(replace(PROFILE.grid, step=True)), id="bool-grid"),
        pytest.param(
            "grant.datatype",
            with_grant(replace(PROFILE.grant, datatype=cast(int, 2.0))),
            id="float-grant-key",
        ),
        pytest.param("window", {"window": None}, id="missing-window"),
        pytest.param("left", {"left": None}, id="missing-left"),
        pytest.param("target_id", {"target_id": "emit.tcl"}, id="tcl-filename"),
        pytest.param("target_id", {"target_id": "emit.lym"}, id="macro-filename"),
        pytest.param("target_id", {"target_id": "emit.pyw"}, id="pyw-filename"),
        pytest.param(
            "source", {"profile": replace(PROFILE, source="emit.tcl")}, id="source-script"
        ),
        pytest.param(
            "rule_bundle", {"profile": replace(PROFILE, rule_bundle="emit.lym")}, id="bundle-file"
        ),
        pytest.param("rule", {"profile": replace(PROFILE, rule="emit.py")}, id="rule-script"),
        pytest.param(
            "allowed_incidental[0].rule",
            with_incidental(replace(INCIDENTAL_ENTRY, rule="deck.lydrc")),
            id="incidental-deck",
        ),
    ],
)
def test_invalid_grid(field: str, changes: dict[str, object]) -> None:
    raw: dict[str, object] = dict(declaration())
    if changes:
        raw.update(changes)
    else:
        del raw[field]
    # TypedDict is static only. Exercise the real boundary with malformed input.
    with pytest.raises(ValueError, match=re.escape(field)):
        resolve(cast(PairSpec, raw))
