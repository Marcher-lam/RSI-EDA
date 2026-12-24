from dataclasses import replace

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.target import Marker, locate
from rsi_eda.synthetic.pair import Target

TARGET = Target(
    target_id="t-4",
    rule="TEST.SPACE",
    layer=17,
    datatype=2,
    window=Rect(11, 2, 21, 18),
    interval=Interval(6, 14),
    min_count=1,
    max_count=1,
    tolerance_dbu=0,
    allowed_incidental=(),
)
BOUND = Marker(
    key="17/2:13,4,17,16",
    rule="TEST.SPACE",
    layer=17,
    datatype=2,
    role_pairs=(("left_route", "right_route"),),
    bounds=Rect(13, 4, 17, 16),
    projection=Interval(4, 16),
    multiplicity=1,
)
ELSEWHERE = replace(BOUND, key="17/2:33,4,37,16", bounds=Rect(33, 4, 37, 16))
NEARBY = replace(BOUND, key="17/2:14,4,18,16", bounds=Rect(14, 4, 18, 16))
OTHER_OWNER = replace(BOUND, role_pairs=(("left_route", "other"),))
AMBIGUOUS = replace(
    NEARBY, role_pairs=(("left_route", "other"), ("left_route", "right_route"))
)


def test_bound_marker() -> None:
    result = locate(TARGET, [BOUND])

    assert result.reason is None
    assert result.target_id == "t-4"
    assert result.marker_keys == ("17/2:13,4,17,16",)

    # A window selects one location without changing the full report or its keys.
    report = [ELSEWHERE, BOUND]
    assert locate(TARGET, report) == result
    shifted = replace(TARGET, target_id="t-5", window=Rect(33, 4, 37, 16))
    there = locate(shifted, report)
    assert there.reason is None
    assert there.target_id == "t-5"
    assert there.marker_keys == ("17/2:33,4,37,16",)
    assert report == [ELSEWHERE, BOUND]

    tight = replace(TARGET, window=Rect(14, 5, 16, 15), tolerance_dbu=1)
    assert locate(tight, report) == result


def test_count_range() -> None:
    target = replace(TARGET, min_count=2, max_count=3)
    exact = replace(BOUND, projection=Interval(6, 14), multiplicity=2)
    unrelated = replace(BOUND, rule="TEST.OTHER", multiplicity=4)

    lower = locate(target, [unrelated, exact])
    assert lower.reason is None
    assert lower.marker_keys == ("17/2:13,4,17,16", "17/2:13,4,17,16")

    upper = locate(target, [exact, NEARBY])
    assert upper.reason is None
    assert upper.marker_keys == ("17/2:13,4,17,16", "17/2:13,4,17,16", "17/2:14,4,18,16")

    reversed_report = locate(target, [NEARBY, exact])
    assert reversed_report.reason is None
    assert reversed_report.marker_keys == ("17/2:14,4,18,16", "17/2:13,4,17,16", "17/2:13,4,17,16")


@pytest.mark.parametrize(
    ("target", "markers", "reason"),
    [
        pytest.param(TARGET, (), "missing_marker", id="empty-report"),
        pytest.param(TARGET, (replace(BOUND, rule="TEST.OTHER"),), "wrong_rule", id="rule"),
        pytest.param(TARGET, (replace(BOUND, layer=18),), "wrong_layer", id="layer"),
        pytest.param(TARGET, (replace(BOUND, datatype=3),), "wrong_layer", id="datatype"),
        pytest.param(TARGET, (OTHER_OWNER,), "wrong_roles", id="different-object"),
        pytest.param(
            TARGET,
            (replace(BOUND, role_pairs=(("right_route", "left_route"),)),),
            "wrong_roles",
            id="swapped-roles",
        ),
        pytest.param(TARGET, (ELSEWHERE,), "wrong_site", id="same-rule-elsewhere"),
        pytest.param(
            replace(TARGET, window=Rect(15, 4, 17, 16), tolerance_dbu=1),
            (BOUND,),
            "wrong_site",
            id="one-dbu-beyond-tolerance",
        ),
        pytest.param(
            replace(TARGET, window=Rect(13, 4, 16, 16)),
            (BOUND,),
            "wrong_site",
            id="right-edge-outside",
        ),
        pytest.param(
            replace(TARGET, window=Rect(13, 5, 17, 16)),
            (BOUND,),
            "wrong_site",
            id="lower-edge-outside",
        ),
        pytest.param(
            replace(TARGET, window=Rect(13, 4, 17, 15)),
            (BOUND,),
            "wrong_site",
            id="upper-edge-outside",
        ),
        pytest.param(
            replace(TARGET, tolerance_dbu=1),
            (replace(BOUND, projection=Interval(7, 16)),),
            "wrong_projection",
            id="misses-start",
        ),
        pytest.param(
            TARGET,
            (replace(BOUND, projection=Interval(4, 13)),),
            "wrong_projection",
            id="misses-end",
        ),
        pytest.param(
            replace(TARGET, min_count=2, max_count=3),
            (BOUND,),
            "too_few",
            id="below-minimum",
        ),
        pytest.param(
            TARGET, (BOUND, replace(BOUND, multiplicity=0)), "invalid_count", id="zero"
        ),
        pytest.param(
            TARGET,
            (replace(BOUND, multiplicity=2), replace(BOUND, multiplicity=-1)),
            "invalid_count",
            id="negative-cannot-cancel",
        ),
        pytest.param(
            TARGET, (replace(BOUND, multiplicity=True),), "invalid_count", id="boolean"
        ),
        pytest.param(TARGET, (BOUND, NEARBY), "too_many", id="two-sites-in-window"),
        pytest.param(
            replace(TARGET, min_count=2, max_count=2),
            (BOUND, ELSEWHERE),
            "too_few",
            id="elsewhere-cannot-fill-quota",
        ),
        pytest.param(TARGET, (BOUND, BOUND), "too_many", id="duplicate-rows"),
        pytest.param(
            TARGET, (replace(BOUND, multiplicity=2),), "too_many", id="repeated-marker"
        ),
        pytest.param(
            TARGET, (BOUND, OTHER_OWNER), "ambiguous_roles", id="same-key-two-owners"
        ),
        pytest.param(
            TARGET, (OTHER_OWNER, BOUND), "ambiguous_roles", id="same-key-reversed"
        ),
        pytest.param(
            TARGET,
            (BOUND, replace(OTHER_OWNER, projection=Interval(8, 16))),
            "ambiguous_roles",
            id="cannot-resolve-ownership-by-trimming-projection",
        ),
        pytest.param(TARGET, (AMBIGUOUS,), "ambiguous_roles", id="multiple-owners"),
        pytest.param(
            TARGET, (BOUND, AMBIGUOUS), "ambiguous_roles", id="no-nearest-pair"
        ),
        pytest.param(
            TARGET, (AMBIGUOUS, BOUND), "ambiguous_roles", id="no-first-pair"
        ),
    ],
)
def test_wrong_site(target: Target, markers: tuple[Marker, ...], reason: str) -> None:
    result = locate(target, markers)

    assert result.reason == reason
    assert result.target_id == "t-4"
    assert result.marker_keys == ()
