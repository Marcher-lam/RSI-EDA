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


def test_initial_connections_and_effective_spacing(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.drs.derive import Baseline, derive_arms

    plan = planned(tmp_path)
    s = scene()
    left, right, via, blocker = s.features

    # The fixed island cannot join the translated metal only after intervention.
    island = replace(blocker, net=right.net, points=((36, 0), (43, 0), (43, 10), (36, 10)))
    short = replace(island, net=left.net, points=((33, 0), (43, 0), (43, 10), (33, 10)))
    for bad in (island, short):
        with pytest.raises(ValueError, match="partition"):
            derive_arms(plan, Baseline("via-family", replace(s, features=(left, right, via, bad))))

    def under(x: int) -> Baseline:
        metal = replace(blocker, role="under", source="under", net=right.net,
                        points=((x, 0), (24, 0), (24, 2), (x, 2)))
        return Baseline("via-family", replace(s, features=(*s.features, metal)))

    with pytest.raises(ValueError, match="spacing"):
        derive_arms(plan, under(13))
    assert derive_arms(plan, under(15)).arms[0].gap == 4
    shifted = replace(s.goals[0], window=Rect(50, 0, 54, 10))
    with pytest.raises(ValueError, match="measurements"):
        derive_arms(plan, Baseline("via-family", replace(s, goals=(shifted,))))


def test_pair_verification_rebuilds_fixed_conditions(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.drs.derive import Baseline, derive_arms

    plan = planned(tmp_path)
    base = Baseline("via-family", scene())
    clean = derive_arms(plan, base)

    def moved(s: Scene) -> Scene:
        blocker = s.features[-1]
        changed = replace(blocker, points=tuple((x - 2, y) for x, y in blocker.points))
        return replace(s, features=(*s.features[:-1], changed))

    altered = derive_arms(plan, base, lambda side, s: moved(s) if side == "T" else s)
    both = derive_arms(plan, base, lambda _, s: moved(s))
    assert altered.confounded == ("T:blocker",)
    spliced = replace(clean, arms=(clean.arms[0], altered.arms[1]))
    for bad in (spliced, replace(altered, confounded=()), replace(both, confounded=()),
                replace(clean, changes=()), replace(clean, missing=("T:blocker",))):
        with pytest.raises(ValueError, match="derivation"):
            bad.verify(plan)
    for pair in (clean, altered, both):
        pair.verify(plan)


def test_ambiguous_edge_and_hidden_via_support_are_not_the_registered_factor(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.drs.derive import Baseline, derive_arms

    plan = planned(tmp_path)
    s = scene()
    right = s.features[1]
    for x, y in ((14, 0), (15, 4)):
        extra = replace(right, role="under", source="under", protected=True, actions=(),
                        points=((x, y), (24, y), (24, y + 2), (x, y + 2)))
        with pytest.raises(ValueError, match="ambiguous"):
            derive_arms(plan, Baseline("via-family", replace(s, features=(*s.features, extra))))


def test_via_must_be_inside_measured_projection(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.drs.derive import Baseline, derive_arms

    base = scene()
    span = Interval(0, 2)
    d = replace(design(), interval=span, margins=(7, 4))
    plan = register_pair(selected(tmp_path), d, Policy(), Ledger(4))
    goal = replace(base.goals[0], interval=span)
    under = replace(base.features[1], role="under", source="under", actions=(), protected=True,
                    points=((12, 4), (18, 4), (18, 6), (12, 6)))
    hidden = replace(base, features=(*base.features, under), goals=(goal,))
    with pytest.raises(ValueError, match="VIA projection"):
        derive_arms(plan, Baseline("via-family", hidden))
