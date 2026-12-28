"""R02: page through the markers and contributing shapes of one candidate."""

from dataclasses import dataclass, replace
from typing import cast

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.locations import Location
from rsi_eda.physical.full_drc import DrcEvidence, Marker
from rsi_eda.repair.initial import InitialReport, MarkerView
from rsi_eda.tools.inspect import (
    Context,
    Cursor,
    IndexEntry,
    Neighbor,
    ObjectView,
    inspect,
)

# 编译期核对：上游完整报告 DrcEvidence 直接满足只读视图，不需要转换。
_UPSTREAM_VIEW: InitialReport = cast(DrcEvidence, None)


@dataclass(frozen=True)
class _Report:
    """Smallest complete-report view: identity, status and positions."""

    verification_id: str
    report_sha256: str | None
    status: str
    reason: str
    markers: tuple[MarkerView, ...] | None


@dataclass(frozen=True)
class _Position:
    """A report position built by hand: no rectangle or layer unless given."""

    rule: str
    key: str
    multiplicity: int = 1
    bounds: Rect | None = None
    layer: int | None = None
    datatype: int | None = None


_MARKER_BOUNDS = Rect(100, 0, 130, 18)
_REF = Location("R", "R@100")


def _marker(rule: str, key: str, bounds: Rect, multiplicity: int = 1) -> Marker:
    return Marker(
        rule, 71, 3, key, key, bounds, Interval(0, 18), (), multiplicity
    )


def _shape(
    object_id: str, bounds: Rect, *, datatype: int = 3, editable: bool = False
) -> ObjectView:
    return ObjectView(
        object_id=object_id, layer=71, datatype=datatype, bounds=bounds, editable=editable
    )


def _objects() -> dict[str, ObjectView]:
    """Thirteen shapes within 200 DBU of ``R@100``, plus shapes for other cases."""
    objects = {
        # 左侧贡献者：远远伸出邻域窗口，必须整件返回。
        "left_route": _shape("left_route", Rect(-400, -100, 100, 300), editable=True),
        "right_route": _shape("right_route", Rect(130, 0, 230, 40), editable=True),
        # 离违例中心最近的旁观者：受保护的引脚，x 边与违例同侧重合。
        "bystander": ObjectView(
            object_id="bystander",
            layer=71,
            datatype=251,
            bounds=Rect(100, 20, 130, 40),
            source="PIN/p0",
            instance="i0001",
            protected=True,
        ),
        # 右边落在违例左边界线上、只盖住一部分 y 区间：也算落在边界线上。
        "z_stub": _shape("z_stub", Rect(0, 0, 100, 10)),
        # 右边落在左边界线上，但完全在违例 y 范围之外。
        "below": _shape("below", Rect(-50, -30, 100, -5)),
        # 左边落在右边界线上、y 范围重合，但在引脚层而不是违例所在层。
        "pin_edge": _shape("pin_edge", Rect(130, 0, 160, 18), datatype=251),
        # 右边离违例左边界 4 DBU、y 范围盖得住：离得再近也不算落在边界线上。
        "far_left": _shape("far_left", Rect(-500, -50, 96, 60)),
        "far_away": _shape("far_away", Rect(1000, 0, 1100, 18)),
        # ``R@600`` 两条边界边的 y 跨度不同，两侧各有一个贡献者。
        "left2": _shape("left2", Rect(500, 0, 600, 10), editable=True),
        "right2": _shape("right2", Rect(630, 5, 730, 30), editable=True),
        # 左边落在 ``R@600`` 的右边界线上，但它是多边形：包围盒的边不是真实的边。
        "p_right": replace(
            _shape("p_right", Rect(630, 5, 700, 30)), polygon=True
        ),
    }
    for index in range(1, 7):
        objects[f"n{index:02d}"] = _shape(
            f"n{index:02d}", Rect(20 * (index - 1), 100, 10 + 20 * (index - 1), 110)
        )
    return objects


def _context() -> Context:
    return Context(
        report=_Report(
            "v-1",
            "b" * 64,
            "VERIFIED",
            "",
            (
                _marker("R", "R@100", _MARKER_BOUNDS),
                _marker("S", "S@400", Rect(400, 0, 430, 18), multiplicity=3),
                _marker("R", "R@600", Rect(600, 0, 630, 30)),
            ),
        ),
        objects=_objects(),
        geometry_version="rev-1",
        report_geometry_version="rev-1",
        page_size=12,
    )


def _sides(items: tuple[Neighbor, ...]) -> dict[str, str | None]:
    return {item.shape.object_id: item.side for item in items}


def test_next_page() -> None:
    context = _context()

    index = inspect(context)

    assert index.rule_counts == {"R": 2, "S": 3}
    assert list(index.rule_counts) == ["R", "S"]
    assert [(entry.location, entry.multiplicity) for entry in index.index] == [
        (_REF, 1),
        (Location("S", "S@400"), 3),
        (Location("R", "R@600"), 1),
    ]
    assert index.index[0] == IndexEntry(_REF, 1, _MARKER_BOUNDS)

    # 从索引里取到的位置直接用来定位。
    ref = index.index[0].location
    first = inspect(context, ref=ref)

    assert first.total == 13
    assert first.window == Rect(-100, -200, 330, 218)
    assert first.truncated is True
    cursor = first.cursor
    assert isinstance(cursor, Cursor)
    assert cursor.offset == 12
    assert [item.shape.object_id for item in first.items] == [
        "below",
        "bystander",
        "far_left",
        "left_route",
        "n01",
        "n02",
        "n03",
        "n04",
        "n05",
        "n06",
        "pin_edge",
        "right_route",
    ]

    second = inspect(context, ref=ref, offset=cursor)

    assert [item.shape.object_id for item in second.items] == ["z_stub"]
    assert second.truncated is False
    assert second.cursor is None
    # 同一页也可以直接用非负整数偏移取到。
    assert inspect(context, ref=ref, offset=12).items == second.items

    # 完整对象和来源：不按邻域窗口裁剪，权限与来源照实带回。
    by_id = {item.shape.object_id: item for item in (*first.items, *second.items)}
    assert by_id["left_route"].shape.bounds == Rect(-400, -100, 100, 300)
    assert by_id["left_route"].shape.editable is True
    assert by_id["bystander"].shape.source == "PIN/p0"
    assert by_id["bystander"].shape.instance == "i0001"
    assert by_id["bystander"].shape.protected is True
    assert by_id["bystander"].shape.editable is False

    # 只凭本层图形的边恰好落在违例边界线上认定贡献，从不凭距离远近。
    assert _sides((*first.items, *second.items)) == {
        "below": None,
        "bystander": None,
        "far_left": None,
        "left_route": "left",
        "n01": None,
        "n02": None,
        "n03": None,
        "n04": None,
        "n05": None,
        "n06": None,
        "pin_edge": None,
        "right_route": "right",
        "z_stub": "left",
    }

    # 两条边界边的 y 跨度不同：只盖住自己一侧的图形也是贡献者，不漏报。
    short = inspect(context, ref=Location("R", "R@600"))
    assert short.total == 3
    assert _sides(short.items) == {
        "left2": "left",
        "p_right": None,
        "right2": "right",
    }

    # 报告没有注明层：不把任何图形绑成贡献者，并报缺口。
    unlayered = inspect(
        replace(
            context,
            report=_Report(
                "v-1",
                "b" * 64,
                "VERIFIED",
                "",
                (_Position("R", "R@100", bounds=_MARKER_BOUNDS),),
            ),
        ),
        ref=_REF,
    )
    assert unlayered.total == 13
    assert set(_sides(unlayered.items).values()) == {None}
    assert "marker_layer_unknown" in unlayered.gaps

    with pytest.raises(ValueError, match="unknown violation"):
        inspect(context, ref=Location("R", "R@nowhere"))
    with pytest.raises(ValueError, match="offset"):
        inspect(context, ref=ref, offset=-1)


def test_stale_report() -> None:
    context = _context()
    # 草稿改动：右侧对象右移 10 DBU，几何版本前进，报告仍是旧稿的。
    moved = replace(context.objects["right_route"], bounds=Rect(140, 0, 240, 40))
    changed = replace(
        context,
        geometry_version="rev-2",
        objects={**context.objects, "right_route": moved},
    )

    stale = inspect(changed, ref=_REF)

    assert stale.geometry_version == "rev-2"
    assert stale.stale_report is True
    assert stale.report_geometry_version == "rev-1"
    assert stale.covers_draft is False
    # 当前草稿的对象照实可见：旧边界上已没有它的边，也不被说成已由报告验证。
    right = next(
        item for item in stale.items if item.shape.object_id == "right_route"
    )
    assert right.shape.bounds == Rect(140, 0, 240, 40)
    assert right.side is None

    # 对照：报告与草稿同版时才算覆盖。
    fresh = inspect(context, ref=_REF)
    assert fresh.geometry_version == "rev-1"
    assert fresh.stale_report is False
    assert fresh.covers_draft is True

    # 旧游标绑定旧候选：换稿后不能拿它续页，游标自身也不能带负偏移。
    assert fresh.cursor is not None
    with pytest.raises(ValueError, match="another candidate"):
        inspect(changed, ref=_REF, offset=fresh.cursor)
    with pytest.raises(ValueError, match="offset"):
        replace(fresh.cursor, offset=-20)

    # 报告版本不变而几何已前进：索引同样标为旧报告。
    index = inspect(changed)
    assert index.geometry_version == "rev-2"
    assert index.stale_report is True
    assert index.covers_draft is False

    # 缺报告：不覆盖任何草稿，也不报成零违例。
    missing = inspect(
        replace(context, report=_Report("v-1", None, "UNVERIFIED", "", None))
    )
    assert missing.covers_draft is False
    assert missing.rule_counts == {}
    assert "missing_report" in missing.gaps

    # 报告在但未验证：同样不覆盖草稿。
    unverified = inspect(
        replace(
            context,
            report=_Report(
                "v-1",
                "b" * 64,
                "UNVERIFIED",
                "scope insufficient",
                (_marker("R", "R@100", _MARKER_BOUNDS),),
            ),
        )
    )
    assert unverified.covers_draft is False
    assert unverified.rule_counts == {"R": 1}
    assert "unverified_report" in unverified.gaps

    # 违例位置未知：报缺口，不编造邻域。
    unknown = inspect(
        replace(
            context,
            report=_Report(
                "v-1",
                "b" * 64,
                "VERIFIED",
                "",
                (_Position("R", "R@?", layer=71, datatype=3),),
            ),
        ),
        ref=Location("R", "R@?"),
    )
    assert unknown.items == ()
    assert unknown.total == 0
    assert unknown.window is None
    assert "position_unknown" in unknown.gaps


def test_index_is_bounded_for_large_reports() -> None:
    markers = tuple(
        _marker("R", f"R@{i}", Rect(100 + 40 * i, 0, 130 + 40 * i, 18))
        for i in range(20)
    )
    context = replace(
        _context(), report=_Report("v-1", "b" * 64, "VERIFIED", "", markers)
    )
    index = inspect(context)
    assert len(index.index) == 16
    assert index.truncated is True
    assert index.rule_counts == {"R": 20}
    ref = index.index[0].location
    assert inspect(context, ref=ref).total >= 13
