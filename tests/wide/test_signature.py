from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import klayout.db as db
import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.signature import Feature, Goal, Instance, Scene, scene_signature

GRID = GridPolicy(rule_bundle="deck", x_period=8, y_period=4)
OUTLINE = ((0, 0), (6, 0), (6, 4), (4, 4), (4, 8), (0, 8))


def scene(prefix: str, dx: int) -> Scene:
    items = tuple(
        Feature(role, prefix + "via", prefix + "signal", 20, 1,
                tuple((x + dx + offset, y) for x, y in OUTLINE),
                (Instance(prefix + role, prefix + "child"),), ("left",), False)
        for role, offset in (("near", 0), ("remote", 40))
    )
    return Scene("deck", 1000, items, (Goal("S", ("near",), Rect(dx, 0, dx + 4, 6)),))


def write(scene: Scene, out: Path) -> str:
    layout = db.Layout()
    layout.dbu = scene.dbu_pm / 1_000_000
    top = layout.create_cell("TOP")
    via = layout.create_cell(scene.features[0].path[0].definition)
    via.shapes(layout.layer(20, 1)).insert(db.Polygon([db.Point(*p) for p in OUTLINE]))
    for shape in scene.features:
        top.insert(db.CellInstArray(via.cell_index(), db.Trans(*shape.points[0])))
    layout.write(str(out))
    return sha256(out.read_bytes()).hexdigest()


def test_wide_equivalent_copy(tmp_path: Path) -> None:
    first, copy = scene("one", -1), scene("two", 7)
    assert scene_signature(first, GRID, "v1") == scene_signature(
        replace(copy, features=copy.features[::-1]), GRID, "v1"
    )
    assert write(first, tmp_path / "one.gds") != write(copy, tmp_path / "two.gds")
    a, b = first.features
    rotated = replace(a, points=a.points[1:] + a.points[:1])
    assert scene_signature(first, GRID, "v1") == scene_signature(
        replace(first, features=(rotated, b)), GRID, "v1"
    )


def test_wide_sensitive_grid() -> None:
    base = scene("a", 0)
    key = scene_signature(base, GRID, "v1")
    assert scene_signature(scene("a", 1), GRID, "v1") != key
    first, last = base.features
    separate = Instance("aremote", "independent")
    for changed in (
        replace(last, source="another", path=(separate,)),
        replace(last, path=(separate,)), replace(last, path=()),
        replace(last, path=(replace(last.path[0], mirror=True),)),
        replace(last, protected=True), replace(last, actions=()),
        replace(last, net="new"), replace(last, source="distinct"),
        replace(last, points=((40, 0), (46, 0), (46, 4), (42, 4), (42, 8), (40, 8))),
    ):
        assert scene_signature(replace(base, features=(first, changed)), GRID, "v1") != key
    shifted = replace(base.goals[0], window=Rect(1, 0, 5, 6))
    assert scene_signature(replace(base, goals=(shifted,)), GRID, "v1") != key
    assert scene_signature(base, GRID, "v2") != key
    with pytest.raises(ValueError):
        scene_signature(base, replace(GRID, rule_bundle="other"), "v1")
    with pytest.raises(ValueError):
        scene_signature(replace(base, features=(first, first)), GRID, "v1")


def test_edit_and_target_contract() -> None:
    from rsi_eda.core.geometry import Interval
    from rsi_eda.synthetic.pair import Incidental

    base = scene("a", 0)
    goal = base.goals[0]
    key = scene_signature(base, GRID, "v1")
    extra = Incidental(rule="X", region=goal.window, min_count=0, max_count=1, must_clear=False)
    for different in (
        replace(base, edit_step=2), replace(base, max_delta=5), replace(base, max_actions=2),
        replace(base, bounds=Rect(0, 0, 60, 9)),
        replace(base, goals=(replace(goal, interval=Interval(1, 4)),)),
        replace(base, goals=(replace(goal, max_count=2),)),
        replace(base, goals=(replace(goal, allowed_incidental=(extra,)),)),
    ):
        assert scene_signature(different, GRID, "v1") != key
    offset = scene("b", 8)
    moved = replace(offset, goals=(replace(offset.goals[0], allowed_incidental=(
        replace(extra, region=offset.goals[0].window),
    )),))
    assert scene_signature(moved, GRID, "v1") == scene_signature(
        replace(base, goals=(replace(goal, allowed_incidental=(extra,)),)), GRID, "v1"
    )
