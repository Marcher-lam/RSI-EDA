from collections.abc import Callable
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect, gap


def test_pair_gap() -> None:
    left = Rect(0, 0, 10, 8)
    right = Rect(14, 0, 24, 8)
    assert gap(left, right, Interval(1, 7)) == 4

    # The measurement may span the entire common projection.
    assert gap(left, Rect(17, 2, 24, 12), Interval(2, 8)) == 7


@pytest.mark.parametrize(
    "invalid_call",
    [
        pytest.param(
            lambda: gap(Rect(0, 0, 10, 8), Rect(14, 0, 24, 8), Interval(7, 10)),
            id="above-projection",
        ),
        pytest.param(
            lambda: gap(Rect(0, 0, 10, 8), Rect(14, 2, 24, 9), Interval(1, 7)),
            id="below-right",
        ),
        pytest.param(
            lambda: gap(Rect(0, 0, 10, 8), Rect(14, 2, 24, 9), Interval(3, 9)),
            id="above-left",
        ),
        pytest.param(
            lambda: gap(Rect(0, 2, 10, 9), Rect(14, 0, 24, 8), Interval(1, 7)),
            id="below-left",
        ),
        pytest.param(
            lambda: gap(Rect(0, 2, 10, 9), Rect(14, 0, 24, 8), Interval(3, 9)),
            id="above-right",
        ),
        # cast leaves the malformed runtime inputs unchanged.
        pytest.param(lambda: Rect(0, 0, cast(int, 4.5), 8), id="fractional-coordinate"),
        pytest.param(lambda: Interval(1, cast(int, 7.0)), id="float-endpoint"),
        pytest.param(lambda: Rect(False, 0, 10, 8), id="bool-coordinate"),
        pytest.param(lambda: Interval(True, 7), id="bool-endpoint"),
        pytest.param(lambda: Rect(0, 0, 0, 8), id="zero-width"),
        pytest.param(lambda: Rect(0, 0, 10, 0), id="zero-height"),
        pytest.param(lambda: Rect(10, 0, 0, 8), id="reversed-x"),
        pytest.param(lambda: Rect(0, 8, 10, 0), id="reversed-y"),
        pytest.param(lambda: Interval(1, 1), id="empty-interval"),
        pytest.param(lambda: Interval(7, 1), id="reversed-interval"),
    ],
)
def test_outside_span(invalid_call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        invalid_call()
