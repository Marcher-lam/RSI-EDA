from dataclasses import replace
from pathlib import Path

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.drs.protocol import Design, Ledger, PairPlan, Policy, register_pair
from rsi_eda.wide.signature import Feature, Goal, Scene
from .test_protocol import selected


def design() -> Design:
    return Design("p1", Interval(2, 8), (6, 2), Interval(0, 10))


def planned(root: Path) -> PairPlan:
    return register_pair(selected(root), design(), Policy(), Ledger(4))


def scene() -> Scene:
    def shape(role: str, x: int, w: int, net: str) -> Feature:
        y, t = (4, 6) if role == "via" else (0, 10)
        return Feature(role, role, net, 2 if role == "via" else 1, 0,
                       ((x, y), (x + w, y), (x + w, t), (x, t)),
                       actions=("translate_x",) if role == "right" else (),
                       protected=role != "right")

    goal = Goal("SPACE", ("left", "right"), Rect(10, 0, 14, 10), Interval(0, 10),
                layer=1, datatype=0)
    return Scene("controlled", 1000, (shape("left", 0, 10, "a"), shape("right", 14, 20, "b"),
                                     shape("via", 18, 2, "b"), shape("blocker", 50, 5, "c")),
                 (goal,), Rect(0, 0, 64, 10), max_delta=4, max_actions=1)


def test_drs_single_baseline(tmp_path: Path) -> None:
    from rsi_eda.drs.derive import Baseline, derive_arms

    base = Baseline("via-family", scene())
    pair = derive_arms(planned(tmp_path), base)
    c, t = pair.arms
    assert c.baseline == t.baseline == base.digest
    assert c.family == t.family == "via-family" and c.signature != t.signature
    assert c.gap == t.gap == 4 and (c.margin, t.margin) == (6, 2)
    assert not pair.missing and not pair.confounded
    assert pair.changes == ("margin", "via_x")


def test_drs_second_factor(tmp_path: Path) -> None:
    from rsi_eda.drs.derive import Baseline, derive_arms

    def changed(side: str, expected: Scene) -> Scene:
        if side == "C":
            return expected
        f = expected.features[-1]
        obstacle = replace(f, points=tuple((x - 10, y) for x, y in f.points))
        return replace(expected, features=(*expected.features[:-1], obstacle))

    base = Baseline("via-family", scene())
    plan = planned(tmp_path)
    pair = derive_arms(plan, base, changed)
    assert pair.confounded == ("T:blocker",) and not pair.missing
    missing = derive_arms(plan, base, lambda _, s: replace(s, features=s.features[:-1]))
    assert "T:blocker" in missing.missing and not missing.confounded


def test_drs_axis_and_edit_contract(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.drs.derive import Baseline, derive_arms

    plan = planned(tmp_path)
    s = scene()
    for bad in (replace(s, goals=(replace(s.goals[0], axis="x"),)),
                replace(s, edit_step=2), replace(s, max_delta=1), replace(s, max_actions=0)):
        with pytest.raises(ValueError):
            derive_arms(plan, Baseline("via-family", bad))
