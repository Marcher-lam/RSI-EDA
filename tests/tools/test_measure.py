"""R04: measure joint geometry, effective edges and what cannot be decided."""

from dataclasses import replace

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.measure import (
    Contributor,
    Kind,
    Measurement,
    Point,
    measure,
)

_SPAN = Interval(0, 18)


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    y0: int = 0,
    y1: int = 18,
    datatype: int = 3,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=71,
        datatype=datatype,
        bounds=Rect(x0, y0, x1, y1),
    )


# 设计 §7.2 的三矩形：同层 A、C 重叠，B 在右侧，y 区间都是 [0, 18]。
_A = _shape("A", 0, 90)
_C = _shape("C", 30, 88)
_B = _shape("B", 117, 207)
_LEFT_RIGHT = (("A", "C"), ("B",))
_SUBJECTS = ("A", "C", "B")
_A_AND_B = (Contributor("A", "left", 90), Contributor("B", "right", 117))


def _measured(
    kind: Kind,
    value: int,
    worst: Point,
    contributors: tuple[Contributor, ...],
    subjects: tuple[str, ...],
    uncovered: tuple[Interval, ...] = (),
) -> Measurement:
    return Measurement(
        kind,
        "MEASURED",
        "",
        subjects=subjects,
        value=value,
        worst=worst,
        contributors=contributors,
        uncovered=uncovered,
    )


def test_edge_takeover() -> None:
    initial = measure("spacing", {"A": _A, "C": _C, "B": _B}, _SPAN, _LEFT_RIGHT)

    assert initial == _measured("spacing", 27, Point(90, 0), _A_AND_B, _SUBJECTS)
    assert initial.decidable is True
    assert initial.unit == "DBU"

    # A 的右边退 4：左侧有效边由 C 接管，实际间距变成 29。
    retreated = measure(
        "spacing",
        {"A": replace(_A, bounds=Rect(0, 0, 86, 18)), "C": _C, "B": _B},
        _SPAN,
        _LEFT_RIGHT,
    )

    assert retreated == _measured(
        "spacing",
        29,
        Point(88, 0),
        (Contributor("C", "left", 88), Contributor("B", "right", 117)),
        _SUBJECTS,
    )

    # 撤销后改为 B 右移 4，间距变成 31。测量无状态，撤销即把 A 原样传入。
    moved = measure(
        "spacing",
        {"A": _A, "C": _C, "B": replace(_B, bounds=Rect(121, 0, 211, 18))},
        _SPAN,
        _LEFT_RIGHT,
    )

    assert moved == _measured(
        "spacing",
        31,
        Point(90, 0),
        (Contributor("A", "left", 90), Contributor("B", "right", 121)),
        _SUBJECTS,
    )

    # A 只盖住区间上半段时：全局最差点落在 y=6，而不是区间起点。
    upper = measure(
        "spacing",
        {"A": replace(_A, bounds=Rect(0, 6, 90, 18)), "C": _C, "B": _B},
        _SPAN,
        _LEFT_RIGHT,
    )

    assert upper == _measured("spacing", 27, Point(90, 6), _A_AND_B, _SUBJECTS)

    # 全局最差点取并列最小处里 y 最低的一个。
    tied = measure(
        "spacing",
        {
            "C1": _shape("C1", 30, 90, 0, 4),
            "C2": _shape("C2", 30, 90, 14, 18),
            "D": _shape("D", 0, 80),
            "A": _shape("A", 60, 90, 8, 12),
            "B": _B,
        },
        _SPAN,
        (("C1", "C2", "D", "A"), ("B",)),
    )

    assert (tied.value, tied.worst, tied.contributors) == (
        27,
        Point(90, 0),
        (Contributor("C1", "left", 90), Contributor("B", "right", 117)),
    )

    # 同一侧并列的有效边：两个图形都是贡献者。
    both = measure(
        "spacing",
        {"A": _A, "A2": _shape("A2", 60, 90), "B": _B},
        _SPAN,
        (("A", "A2"), ("B",)),
    )

    assert (both.value, both.contributors) == (
        27,
        (Contributor("A", "left", 90), Contributor("A2", "left", 90))
        + (Contributor("B", "right", 117),),
    )

    # 右侧两个图形的联合边取最靠左的一个。
    nearer = measure(
        "spacing",
        {"A": _A, "B": _B, "B2": _shape("B2", 110, 200)},
        _SPAN,
        (("A",), ("B", "B2")),
    )

    assert (nearer.value, nearer.worst, nearer.contributors) == (
        20,
        Point(90, 0),
        (Contributor("A", "left", 90), Contributor("B2", "right", 110)),
    )


def test_unknown_measure() -> None:
    polygon = replace(_A, polygon=True)

    # 多边形的宽度不支持：不用包围盒补一个值，结果点名是哪个图形。
    width = measure("width", {"A": polygon}, _SPAN, (("A",),))

    assert (width.status, width.value, width.worst) == ("UNSUPPORTED", None, None)
    assert (width.contributors, width.subjects) == ((), ("A",))
    assert width.decidable is False
    assert "polygon" in width.reason and "bounding box" in width.reason

    # 多边形参与联合间距时同样不支持。
    boxed = measure("spacing", {"A": polygon, "B": _B}, _SPAN, (("A",), ("B",)))

    assert (boxed.status, boxed.value, boxed.subjects) == (
        "UNSUPPORTED",
        None,
        ("A", "B"),
    )

    # 对照：矩形的宽度是它的窄边，并标出构成窄边的两条边。长边不是宽度。
    flat = measure("width", {"A": _A}, _SPAN, (("A",),))

    assert flat == _measured(
        "width",
        18,
        Point(0, 0),
        (Contributor("A", "bottom", 0), Contributor("A", "top", 18)),
        ("A",),
    )
    post = measure("width", {"P": _shape("P", 0, 10, 0, 200)}, Interval(2, 8), (("P",),))

    assert post == _measured(
        "width",
        10,
        Point(0, 2),
        (Contributor("P", "left", 0), Contributor("P", "right", 10)),
        ("P",),
    )

    via = _shape("V", 10, 20, 10, 20)
    left_half = _shape("M1", 6, 15, 6, 24)
    right_half = _shape("M2", 15, 26, 6, 24)
    via_span = Interval(10, 20)
    via_and_metal = (("V",), ("M1", "M2"))

    # 覆盖层缺失：点名的金属不在几何里，记未知，并列出缺的是哪些。
    unknown = measure(
        "coverage", {"V": via, "M2": right_half}, via_span, via_and_metal
    )

    assert (unknown.status, unknown.value, unknown.subjects) == (
        "UNKNOWN",
        None,
        ("V", "M2"),
    )
    assert "M1" in unknown.reason and "M2" not in unknown.reason

    # 无相关通孔：这里没有要测的通孔，记不适用。
    absent = measure(
        "coverage",
        {"V": via, "M1": left_half, "M2": right_half},
        via_span,
        (("V9",), ("M1", "M2")),
    )

    assert (absent.status, absent.value) == ("NOT_APPLICABLE", None)
    assert "V9" in absent.reason

    # 对照：覆盖层齐全时从联合金属计算。两块各盖一半，合起来才盖住通孔。
    covered = measure(
        "coverage",
        {"V": via, "M1": left_half, "M2": right_half},
        via_span,
        via_and_metal,
    )

    assert covered == _measured(
        "coverage", 4, Point(10, 10), (Contributor("M1", "left", 6),), ("V", "M1", "M2")
    )
    assert covered.decidable is True

    # 两块重叠的金属共享同一条联合边：两个都是贡献者。
    stacked = measure(
        "coverage",
        {
            "V": via,
            "L1": _shape("L1", 6, 15, 6, 24),
            "L2": _shape("L2", 6, 12, 8, 22),
            "R": _shape("R", 15, 26, 6, 24),
        },
        via_span,
        (("V",), ("L1", "L2", "R")),
    )

    assert stacked == _measured(
        "coverage",
        4,
        Point(10, 10),
        (Contributor("L1", "left", 6), Contributor("L2", "left", 6)),
        ("V", "L1", "L2", "R"),
    )

    # 只有一块：联合金属没有盖住整个通孔，不给余量。
    alone = measure("coverage", {"V": via, "M1": left_half}, via_span, (("V",), ("M1",)))

    assert (alone.status, alone.value, alone.uncovered) == (
        "UNCOVERED",
        None,
        (Interval(10, 20),),
    )

    # 通孔右半完全没有金属：两块的包围盒包住了通孔，联合区域却没有。
    hollow = measure(
        "coverage",
        {"V": via, "M1": left_half, "M2": _shape("M2", 30, 40, 6, 24)},
        via_span,
        via_and_metal,
    )

    assert (hollow.status, hollow.value) == ("UNCOVERED", None)

    # 通孔中间缺一段金属：两端各有一块，缺口夹在中间，联合区域没有连成一片。
    split = measure(
        "coverage",
        {"V": via, "M1": _shape("M1", 6, 12, 6, 24), "M2": _shape("M2", 15, 30, 6, 24)},
        via_span,
        via_and_metal,
    )

    assert (split.status, split.value) == ("UNCOVERED", None)

    # 上下边距同样从联合金属算：两块都没越过通孔上边时余量为 0。最差点取
    # 最低的 x，那里只有 M1 盖在通孔上方，贡献者就只有 M1。
    flush = measure(
        "coverage",
        {
            "V": via,
            "M1": replace(left_half, bounds=Rect(6, 6, 15, 20)),
            "M2": replace(right_half, bounds=Rect(15, 6, 26, 20)),
        },
        via_span,
        via_and_metal,
    )

    assert flush == _measured(
        "coverage",
        0,
        Point(10, 20),
        (Contributor("M1", "top", 20),),
        ("V", "M1", "M2"),
    )

    # 只盖住通孔下半段：量到的只是盖住的部分，缺的上半段单列，不可判定。
    lower = measure(
        "coverage", {"V": via, "M": _shape("M", 6, 26, 6, 15)}, via_span, (("V",), ("M",))
    )

    assert lower == _measured(
        "coverage",
        4,
        Point(10, 10),
        (Contributor("M", "left", 6),),
        ("V", "M"),
        (Interval(15, 20),),
    )
    assert lower.decidable is False

    # 通孔不在这个测量区间内：没有可测的对象，记不适用。
    elsewhere = measure(
        "coverage", {"V": via, "M1": left_half}, Interval(30, 40), (("V",), ("M1",))
    )

    assert (elsewhere.status, elsewhere.value) == ("NOT_APPLICABLE", None)

    # 区间只盖住通孔的一部分：不能只量这一截就说可判定。整颗通孔都得在区间内。
    clipped = measure(
        "coverage",
        {"V": via, "M": _shape("M", 6, 26, 6, 15)},
        Interval(10, 15),
        (("V",), ("M",)),
    )

    assert (clipped.status, clipped.value) == ("NOT_APPLICABLE", None)

    # 多边形的通孔：不管金属齐不齐，都先说明不支持。
    odd_via = measure(
        "coverage", {"V": replace(via, polygon=True)}, via_span, via_and_metal
    )

    assert (odd_via.status, odd_via.subjects) == ("UNSUPPORTED", ("V",))

    # 金属是多边形时同样不支持：不拿它的包围盒当轮廓去算余量。
    odd_metal = measure(
        "coverage",
        {"V": via, "M1": replace(left_half, polygon=True), "M2": right_half},
        via_span,
        via_and_metal,
    )

    assert (odd_metal.status, odd_metal.value, odd_metal.subjects) == (
        "UNSUPPORTED",
        None,
        ("V", "M1", "M2"),
    )

    # 左右两个联合体叠在一起时，负值就是重叠量；左组整体跑到右组右边时，既不是
    # 间距也不是重叠，不给出数值。
    overlapped = measure(
        "spacing",
        {"L": _shape("L", 0, 100), "R": _shape("R", 50, 150)},
        _SPAN,
        (("L",), ("R",)),
    )
    crossed = measure(
        "spacing",
        {"L": _shape("L", 200, 300), "R": _shape("R", 0, 100)},
        _SPAN,
        (("L",), ("R",)),
    )

    assert (overlapped.value, overlapped.contributors) == (
        -50,
        (Contributor("L", "left", 100), Contributor("R", "right", 50)),
    )
    assert (crossed.status, crossed.value) == ("UNKNOWN", None)

    with pytest.raises(ValueError, match="empty"):
        measure("coverage", {"V": via}, via_span, (("V",), ()))
    with pytest.raises(ValueError, match="own metal"):
        measure("coverage", {"V": via}, via_span, (("V",), ("V",)))

    # 间距只盖住部分区间：量到的只是盖住的那段，缺的那段单列，不可判定。
    partial = measure(
        "spacing",
        {"A": _A, "C": _C, "B": replace(_B, bounds=Rect(117, 4, 207, 18))},
        _SPAN,
        _LEFT_RIGHT,
    )

    assert partial == _measured(
        "spacing", 27, Point(90, 4), _A_AND_B, _SUBJECTS, (Interval(0, 4),)
    )
    assert partial.decidable is False

    # 整段都没有盖住：记未覆盖，不给出数值。三段相邻的缺口并成整个区间。
    none = measure(
        "spacing",
        {"D": _shape("D", 0, 80, 0, 2), "B": replace(_B, bounds=Rect(117, 4, 207, 18))},
        _SPAN,
        (("D",), ("B",)),
    )

    assert (none.status, none.value, none.uncovered) == ("UNCOVERED", None, (_SPAN,))

    # 宽度只盖住部分区间，或完全不盖。
    half = measure("width", {"A": _A}, Interval(0, 30), (("A",),))

    assert (half.value, half.worst, half.uncovered, half.decidable) == (
        18,
        Point(0, 0),
        (Interval(18, 30),),
        False,
    )
    outside = measure("width", {"A": _A}, Interval(30, 40), (("A",),))

    assert (outside.status, outside.value, outside.uncovered) == (
        "UNCOVERED",
        None,
        (Interval(30, 40),),
    )

    # 区间比图形长：最差点取区间内第一个被盖住的位置，两头缺的各列一段。
    overlong = measure("width", {"A": _A}, Interval(-10, 30), (("A",),))

    assert (overlong.value, overlong.worst, overlong.uncovered) == (
        18,
        Point(0, 0),
        (Interval(-10, 0), Interval(18, 30)),
    )

    # 请求本身不成立时拒绝：点名的图形不在几何里、几何里的键与对象 ID 对不上、
    # 同一组混层或重名、同一图形落在两侧、分组数量不对。
    with pytest.raises(ValueError, match="unknown shape reference"):
        measure("spacing", {"A": _A, "B": _B}, _SPAN, (("A", "Z"), ("B",)))
    with pytest.raises(ValueError, match="object id"):
        measure("spacing", {"A": _A, "B": _A}, _SPAN, (("A",), ("B",)))
    with pytest.raises(ValueError, match="object id"):
        measure("coverage", {"V": _A, "M1": left_half}, _SPAN, (("V",), ("M1",)))
    with pytest.raises(ValueError, match="mixes layers"):
        measure(
            "spacing",
            {"A": _A, "P": _shape("P", 60, 90, datatype=251), "B": _B},
            _SPAN,
            (("A", "P"), ("B",)),
        )
    with pytest.raises(ValueError, match="both sides"):
        measure("spacing", {"A": _A, "B": _B}, _SPAN, (("A",), ("A", "B")))
    with pytest.raises(ValueError, match="twice"):
        measure("spacing", {"A": _A, "B": _B}, _SPAN, (("A", "A"), ("B",)))
    with pytest.raises(ValueError, match="left group"):
        measure("spacing", {"A": _A}, _SPAN, (("A",),))
    with pytest.raises(ValueError, match="exactly one"):
        measure("width", {"A": _A, "B": _B}, _SPAN, (("A", "B"),))
