from collections import Counter
from typing import cast

import pytest

from rsi_eda.gates.locations import Location, RuleCounts, diff


def test_multiplicity() -> None:
    ra = Location("R", "a")
    sb = Location("S", "b")
    parent = Counter([ra, ra, sb])
    candidate = Counter([Location("R", "a")])

    delta = diff(parent, candidate)

    assert delta.removed == Counter({ra: 1, sb: 1})
    assert delta.retained == Counter({ra: 1})
    assert delta.added == Counter()
    assert delta.by_rule == {
        "R": RuleCounts(removed=1, added=0, retained=1),
        "S": RuleCounts(removed=1, added=0, retained=0),
    }


def test_relocated() -> None:
    ra = Location("R", "a")
    rb = Location("R", "b")
    rc = Location("R", "c")
    candidate = Counter([rc])

    delta = diff(Counter([ra, rb]), candidate)

    assert delta.added == Counter({rc: 1})
    assert delta.removed == Counter({ra: 1, rb: 1})
    assert delta.retained == Counter()
    assert delta.by_rule == {"R": RuleCounts(removed=2, added=1, retained=0)}
    assert diff(Counter([rb, ra]), candidate) == delta


def test_same_position_different_rules() -> None:
    ra = Location("R", "a")
    sb = Location("S", "b")
    tb = Location("T", "b")
    parent = Counter({ra: 2, sb: 2})
    candidate = Counter({ra: 4, tb: 1})

    delta = diff(parent, candidate)

    assert delta.removed == Counter({sb: 2})
    assert delta.added == Counter({ra: 2, tb: 1})
    assert delta.retained == Counter({ra: 2})
    assert delta.by_rule == {
        "R": RuleCounts(removed=0, added=2, retained=2),
        "S": RuleCounts(removed=2, added=0, retained=0),
        "T": RuleCounts(removed=0, added=1, retained=0),
    }
    assert diff(Counter({sb: 2, ra: 2}), Counter({tb: 1, ra: 4})) == delta


@pytest.mark.parametrize(
    ("rule", "key"),
    [
        ("R", ""),
        ("R", "  "),
        ("", "a"),
        ("R", cast(str, None)),
        ("R", cast(str, 42)),
    ],
)
def test_unresolved_location(rule: str, key: str) -> None:
    with pytest.raises(ValueError):
        Location(rule, key)


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(Counter([cast(Location, None)]), id="missing-location"),
        pytest.param(Counter({Location("R", "a"): -1}), id="negative"),
        pytest.param(Counter({Location("R", "a"): cast(int, 0.5)}), id="fraction"),
        pytest.param(Counter({Location("R", "a"): True}), id="boolean"),
    ],
)
def test_invalid_multiset(report: Counter[Location]) -> None:
    with pytest.raises(ValueError):
        diff(report, Counter())
    with pytest.raises(ValueError):
        diff(Counter(), report)
