"""R05: preview one change read-only before any formal check."""

from dataclasses import replace

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import (
    GAPS,
    SIDES,
    Blocker,
    Change,
    Draft,
    Limits,
    Parent,
    PreviewResult,
    Relation,
    draft_digest,
    draft_identity,
    may_edit,
    preview,
    window_gap,
)

_DIGEST = "p" * 64
_OVER = Interval(0, 18)
# 正式检查才会用的词。预演的日志和结论里一个都不该出现。
_FORMAL = (
    "PASSED",
    "REJECTED",
    "ADVANCE",
    "UNVERIFIED",
    "VERIFIED",
    "INVALID",
    "ADMITTED",
    "DRC",
)


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    y0: int = 0,
    y1: int = 18,
    *,
    layer: int = 71,
    datatype: int = 3,
    editable: bool = False,
    protected: bool = False,
    polygon: bool = False,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=layer,
        datatype=datatype,
        bounds=Rect(x0, y0, x1, y1),
        editable=editable,
        protected=protected,
        polygon=polygon,
    )


# 设计 §7.2 的三矩形，外加右侧邻居 R。只有 B 获准编辑。
_A = _shape("A", 0, 90)
_C = _shape("C", 30, 88)
_B = _shape("B", 117, 207, editable=True)
_R = _shape("R", 215, 300)
_FOUR = {"A": _A, "C": _C, "B": _B, "R": _R}
_FULL = Limits(relations=256, objects=16)


def _draft(objects: dict[str, ObjectView], bounds: Rect | None = None) -> Draft:
    return Draft(
        parent_digest=_DIGEST, revision="rev-2", objects=objects, bounds=bounds
    )


def _nudged(**extra: ObjectView) -> dict[str, ObjectView]:
    """The four shapes with B moved 4 DBU to the right."""
    return {**_FOUR, "B": _shape("B", 121, 211, editable=True), **extra}


def _crowd() -> dict[str, ObjectView]:
    """125 neighbours of B's old place and 129 of a place 800 DBU to the right."""
    crowd = {
        f"o{index:03d}": _shape(f"o{index:03d}", 210 + index, 211 + index)
        for index in range(125)
    }
    for index in range(64):
        crowd[f"nL{index:02d}"] = _shape(f"nL{index:02d}", 850 + index, 851 + index)
    for index in range(65):
        crowd[f"nR{index:02d}"] = _shape(f"nR{index:02d}", 1008 + index, 1009 + index)
    return crowd


def _formal(result: PreviewResult) -> list[str]:
    """Every text in the result that uses a word only a formal check may use."""
    texts = [result.outcome, result.reason]
    for entry in result.log:
        texts += [entry.event, entry.detail]
    return [text for text in texts if any(word in text for word in _FORMAL)]


def test_relation_cap() -> None:
    # B 右移 4：原位与新位对每个同层邻居的间距都列出来，先新位后原位。
    # 上下叠放的 U 在邻域窗口里，但它不是水平间距关系。S 只在 y∈[4,10]
    # 上与 B 相对，它那条间距也只在那一小段上成立。
    moved = _shape("B", 121, 211, editable=True)
    stacked = _shape("U", 117, 207, 20, 40)
    short = _shape("S", 230, 260, 4, 10)
    still = {"U": stacked, "S": short}
    small = preview(
        Parent(_DIGEST, {**_FOUR, **still}),
        _draft({**_FOUR, "B": moved, **still}),
        _FULL,
    )

    assert small.outcome == "READY_TO_VERIFY"
    assert small.relations == (
        Relation("B", "new", "A", 31, _OVER),
        Relation("B", "new", "C", 33, _OVER),
        Relation("B", "new", "R", 4, _OVER),
        Relation("B", "new", "S", 19, Interval(4, 10)),
        Relation("B", "original", "A", 27, _OVER),
        Relation("B", "original", "C", 29, _OVER),
        Relation("B", "original", "R", 8, _OVER),
        Relation("B", "original", "S", 23, Interval(4, 10)),
    )
    assert small.changes == (
        Change("B", Rect(117, 0, 207, 18), Rect(121, 0, 211, 18)),
    )
    assert small.windows == (Rect(-79, -200, 411, 218), Rect(-83, -200, 407, 218))
    assert small.objects == ("A", "C", "R", "S", "U")
    assert (small.relations_total, small.relations_examined) == (8, 8)
    assert small.relations_complete is True
    assert (small.truncated, small.truncated_at, small.gaps) == (False, (), ())
    assert (small.parent_digest, small.revision, small.kind) == (
        _DIGEST,
        "rev-2",
        "preview",
    )
    # 结果绑定这一版草稿的内容：同一份草稿摘要相同，多一个图形就不同。
    assert len(small.draft_digest) == 64
    assert preview(
        Parent(_DIGEST, {**_FOUR, **still}),
        _draft({**_FOUR, "B": moved, **still}),
        _FULL,
    ).draft_digest == small.draft_digest

    # 定向多看：只把新位和原位右侧的窗口再放宽 400，才看得到远处的 FAR。
    with_far = {**_FOUR, **still, "FAR": _shape("FAR", 500, 560)}
    base = preview(Parent(_DIGEST, with_far), _draft({**with_far, "B": moved}), _FULL)
    wider = preview(
        Parent(_DIGEST, with_far),
        _draft({**with_far, "B": moved}),
        Limits(relations=256, objects=16, further=(0, 400, 0, 0)),
    )

    assert "FAR" not in base.objects
    assert base.draft_digest != small.draft_digest
    assert wider.windows == (Rect(-79, -200, 811, 218), Rect(-83, -200, 807, 218))
    assert wider.objects == ("A", "C", "FAR", "R", "S", "U")
    assert tuple(item for item in wider.relations if item.neighbor == "FAR") == (
        Relation("B", "new", "FAR", 289, _OVER),
        Relation("B", "original", "FAR", 293, _OVER),
    )

    # 摘要认的是内容：图形任何一个字段变了摘要就变，与映射的顺序无关。
    for altered in (
        replace(moved, polygon=True),
        replace(moved, editable=False),
        replace(moved, protected=True),
        replace(moved, source="VIA/p0"),
        replace(moved, instance="i0001"),
        replace(moved, layer=72),
        replace(moved, datatype=251),
        replace(moved, bounds=Rect(121, 1, 211, 19)),
    ):
        assert draft_digest({"B": altered}) != draft_digest({"B": moved})
    assert draft_digest({"A": _A, "B": moved}) == draft_digest({"B": moved, "A": _A})
    with pytest.raises(ValueError, match="four"):
        Limits(relations=1, objects=1, further=(1, 2, 3))  # type: ignore[arg-type]

    # 另外三个方向各自放宽：左边的 LFT 进入关系，下方的 LOW 和上方的 HIGH
    # 与 B 不在同一高度，只作为邻居被枚举。
    around = {
        **with_far,
        "LFT": _shape("LFT", -350, -300),
        "LOW": _shape("LOW", 150, 180, -300, -250),
        "HIGH": _shape("HIGH", 150, 180, 250, 300),
    }
    all_sides = preview(
        Parent(_DIGEST, around),
        _draft({**around, "B": moved}),
        Limits(relations=256, objects=16, further=(400, 0, 400, 400)),
    )

    assert not {"LFT", "LOW", "HIGH"} & set(base.objects)
    assert all_sides.windows == (
        Rect(-479, -600, 411, 618),
        Rect(-483, -600, 407, 618),
    )
    assert all_sides.objects == ("A", "C", "HIGH", "LFT", "LOW", "R", "S", "U")
    assert tuple(item for item in all_sides.relations if item.neighbor == "LFT") == (
        Relation("B", "new", "LFT", 421, _OVER),
        Relation("B", "original", "LFT", 417, _OVER),
    )
    assert "FAR" not in all_sides.objects

    # 移动把新位送到了原位邻域的边缘或之外：报出缺口并指明方向。只挪 4 的
    # small 没有这样的缺口。
    edge = preview(
        Parent(_DIGEST, _FOUR),
        _draft({**_FOUR, "B": _shape("B", 407, 497, editable=True)}),
        _FULL,
    )
    east = preview(
        Parent(_DIGEST, _FOUR),
        _draft({**_FOUR, "B": _shape("B", 617, 707, editable=True)}),
        _FULL,
    )
    north = preview(
        Parent(_DIGEST, _FOUR),
        _draft({**_FOUR, "B": _shape("B", 117, 218, 207, 236, editable=True)}),
        _FULL,
    )

    assert small.gaps == ()
    assert (edge.outcome, edge.gaps, edge.truncated) == (
        "INSUFFICIENT",
        ("reaches_window_right",),
        False,
    )
    assert east.gaps == ("reaches_window_right",)
    assert "reaches_window_above" in north.gaps
    assert "reaches_window_right" not in north.gaps

    # 恰好碰到边缘也算；四个方向各自报告。新位的另一侧碰到不算。
    for bounds, side in (
        (Rect(317, 0, 407, 18), "right"),
        (Rect(-173, 0, -83, 18), "left"),
        (Rect(117, -218, 207, -200), "below"),
        (Rect(117, 218, 207, 236), "above"),
    ):
        moved_edge = preview(
            Parent(_DIGEST, _FOUR),
            _draft({**_FOUR, "B": replace(_B, bounds=bounds)}),
            _FULL,
        )
        assert moved_edge.gaps == (f"reaches_window_{side}",), side

    # 两个对象朝同一方向触窗：这个方向只报一条。
    pair = preview(
        Parent(_DIGEST, {**_FOUR, "Q": _shape("Q", 400, 430, editable=True)}),
        _draft(
            {
                **_FOUR,
                "B": _shape("B", 617, 707, editable=True),
                "Q": _shape("Q", 900, 930, editable=True),
            }
        ),
        _FULL,
    )

    assert pair.gaps == ("reaches_window_right",)

    # 草稿的身份认的是整份草稿：图形之外，许可范围或 revision 变了，身份也就变了。
    nudged_shapes = {**_FOUR, "B": moved}
    nudged = preview(Parent(_DIGEST, _FOUR), _draft(nudged_shapes), _FULL)
    bounded = preview(
        Parent(_DIGEST, _FOUR),
        replace(_draft(nudged_shapes), bounds=Rect(0, 0, 400, 40)),
        _FULL,
    )
    rebased = preview(
        Parent(_DIGEST, _FOUR),
        replace(_draft(nudged_shapes), revision="rev-3"),
        _FULL,
    )

    assert len(nudged.draft_digest) == 64
    assert bounded.draft_digest != nudged.draft_digest
    assert rebased.draft_digest != nudged.draft_digest
    assert bounded.draft_digest != rebased.draft_digest
    reparented = replace(_draft(nudged_shapes), parent_digest="y" * 64)
    assert draft_identity(reparented) != draft_identity(_draft(nudged_shapes))
    assert draft_identity(_draft(nudged_shapes)) == nudged.draft_digest

    # 父图图形的内容摘要也记下来：换了父图内容而标签没变时能被发现。
    elsewhere = preview(
        Parent(_DIGEST, {**_FOUR, "X": _shape("X", 400, 420)}),
        _draft(nudged_shapes),
        _FULL,
    )

    assert nudged.parent_objects_digest == draft_digest(_FOUR)
    assert elsewhere.parent_objects_digest != nudged.parent_objects_digest
    assert elsewhere.parent_digest == nudged.parent_digest

    # 能不能编辑只在一处判定：标了可编辑但受保护的对象不可编辑。
    assert may_edit(_B)
    assert not may_edit(replace(_B, protected=True))
    assert not may_edit(_A)

    # 视图有身份：上限、额外距离、预期值任一不同，身份就不同。
    assert _FULL.digest == Limits(relations=256, objects=16).digest
    assert _FULL.digest != Limits(relations=5, objects=16).digest
    assert _FULL.digest != Limits(relations=256, objects=17).digest
    assert _FULL.digest != Limits(relations=256, objects=16, neighborhood_dbu=150).digest
    assert _FULL.digest != Limits(relations=256, objects=16, min_spacing_dbu=27).digest
    assert _FULL.digest != _FULL.widened("right", 1).digest
    assert len(_FULL.digest) == 64

    # 缺口的名字只在这里定。
    assert GAPS == (
        "objects_truncated",
        "relations_truncated",
        "unmeasured_relations",
        "reaches_window_left",
        "reaches_window_right",
        "reaches_window_below",
        "reaches_window_above",
    )
    assert window_gap("right") == "reaches_window_right"

    # 结果记住自己所用的上限；按侧放宽由 Limits 自己做。
    assert small.limits == _FULL
    assert wider.limits == Limits(relations=256, objects=16, further=(0, 400, 0, 0))
    assert _FULL.widened("right", 400) == Limits(
        relations=256, objects=16, further=(0, 400, 0, 0)
    )
    assert _FULL.widened("below", 300).widened("below", 50) == Limits(
        relations=256, objects=16, further=(0, 0, 350, 0)
    )
    assert SIDES == ("left", "right", "below", "above")
    with pytest.raises(ValueError, match="side"):
        _FULL.widened("sideways", 10)  # type: ignore[arg-type]
    for bad_reach in (-1, True, 1.5):
        with pytest.raises(ValueError, match="reach must be a nonnegative integer"):
            _FULL.widened("right", bad_reach)  # type: ignore[arg-type]

    # 上限 256，而原位与新位合起来有 257 组关系：A、C、R 与 125 个旧位邻居
    # 在原位，129 个新位邻居在新位。
    crowded = {**_FOUR, **_crowd()}
    capped = preview(
        Parent(_DIGEST, crowded),
        _draft({**crowded, "B": _shape("B", 917, 1007, editable=True)}),
        Limits(relations=256, objects=512),
    )

    assert (capped.relations_total, capped.relations_examined) == (257, 256)
    assert capped.relations_complete is False
    assert capped.truncated is True
    # 对象已经全部枚举，翻页是完成的；截断照样要报，并说明截的是原位那一段。
    assert (capped.objects_total, capped.objects_examined) == (257, 257)
    assert capped.objects_complete is True
    # B 挪了 800，新位也落在原位邻域之外。
    assert (capped.gaps, capped.truncated_at) == (
        ("relations_truncated", "reaches_window_right"),
        ("original",),
    )
    assert capped.outcome == "INSUFFICIENT"
    assert len(capped.relations) == 256
    assert capped.relations[0] == Relation("B", "new", "nL00", 66, _OVER)
    assert capped.relations[128:130] == (
        Relation("B", "new", "nR64", 65, _OVER),
        Relation("B", "original", "A", 27, _OVER),
    )
    assert capped.relations[-1] == Relation("B", "original", "o123", 126, _OVER)

    # 对象没枚举完是另一套状态：关系没到上限，但只算已枚举的对象。
    paged = preview(
        Parent(_DIGEST, crowded),
        _draft({**crowded, "B": _shape("B", 917, 1007, editable=True)}),
        Limits(relations=256, objects=100),
    )

    assert (paged.objects_total, paged.objects_examined) == (257, 100)
    assert paged.objects_complete is False
    assert paged.gaps == ("objects_truncated", "reaches_window_right")
    assert (paged.truncated, paged.truncated_at) == (True, ())
    # 这个总数只覆盖已枚举的对象。
    assert (paged.relations_total, paged.relations_complete) == (100, True)
    assert paged.outcome == "INSUFFICIENT"


def test_local_veto() -> None:
    # B 挪到 800 DBU 外的新位，压在一个受保护的引脚上；原位与新位合起来仍有
    # 257 组关系。压住受保护对象不依赖没看到的那部分，不必看完关系就能淘汰。
    pin = _shape("PIN", 1000, 1030, datatype=251, protected=True)
    crowded = {**_FOUR, "PIN": pin, **_crowd()}
    parent = Parent(_DIGEST, dict(crowded))
    draft = _draft({**crowded, "B": _shape("B", 917, 1007, editable=True)})
    before = (dict(parent.objects), dict(draft.objects))

    vetoed = preview(parent, draft, Limits(relations=256, objects=512))

    assert vetoed.outcome == "LOCAL_BLOCKER"
    assert vetoed.blockers == (
        Blocker("protected_overlap", "B", "PIN", "new place overlaps PIN"),
    )
    assert vetoed.reason == "new place overlaps PIN"
    assert (vetoed.relations_total, vetoed.relations_complete) == (257, False)
    assert vetoed.truncated is True

    # 正式检查一次都没跑：日志里每个阻碍一行、末行是预演结论，没有任何正式判定。
    assert vetoed.kind == "preview"
    assert [entry.event for entry in vetoed.log].count("blocker") == len(vetoed.blockers)
    assert vetoed.log[-1].event == "outcome"
    assert _formal(vetoed) == []

    # 候选、父摘要与 revision 都没动，传进来的两份图形也没被改写。
    assert (dict(parent.objects), dict(draft.objects)) == before
    assert (vetoed.parent_digest, vetoed.revision) == (_DIGEST, "rev-2")

    # 新位置的间距小于预期值（§8.2：新右侧有明确阻碍则回退）。原位上同样小是
    # 既有问题，不算这次改动的阻碍。被截掉的全是原位关系时，照样淘汰。
    tight = preview(
        Parent(_DIGEST, _FOUR),
        _draft(_nudged()),
        Limits(relations=3, objects=16, min_spacing_dbu=27),
    )

    assert tight.outcome == "LOCAL_BLOCKER"
    assert tight.blockers == (
        Blocker("spacing", "B", "R", "gap 4 at the new place is below 27"),
    )
    assert (tight.truncated_at, tight.gaps) == (("original",), ("relations_truncated",))

    # 关系全部看完时也是这样：原位上小于预期值的间距不算，只有新位的算。
    whole = preview(
        Parent(_DIGEST, _FOUR),
        _draft(_nudged()),
        Limits(relations=256, objects=16, min_spacing_dbu=27),
    )

    assert whole.blockers == (
        Blocker("spacing", "B", "R", "gap 4 at the new place is below 27"),
    )
    assert whole.truncated is False

    # 只是贴着受保护对象的边、没有共用面积：不算压住。
    edge = _shape("PIN", 211, 240, datatype=251, protected=True)
    brushed = preview(
        Parent(_DIGEST, {**_FOUR, "PIN": edge}), _draft(_nudged(PIN=edge)), _FULL
    )

    assert (brushed.outcome, brushed.blockers) == ("READY_TO_VERIFY", ())

    # 受保护对象自己也动了：它不许动，压住它的一侧也要报。两个阻碍时取第一个作原因。
    shifted = replace(pin, bounds=Rect(200, 0, 230, 18))
    both = preview(
        Parent(_DIGEST, {**_FOUR, "PIN": pin}),
        _draft(_nudged(PIN=shifted)),
        _FULL,
    )

    assert both.blockers == (
        Blocker("protected_overlap", "B", "PIN", "new place overlaps PIN"),
        Blocker("not_editable", "PIN", None, "PIN is protected"),
    )
    assert both.reason == "new place overlaps PIN"

    # 量不出间距的关系不丢：邻居是多边形时记下缺口，不说可送验。
    odd = replace(_shape("P", 230, 260), polygon=True)
    boxed = preview(
        Parent(_DIGEST, {**_FOUR, "P": odd}), _draft(_nudged(P=odd)), _FULL
    )

    assert boxed.relations[:4] == (
        Relation("B", "new", "A", 31, _OVER),
        Relation("B", "new", "C", 33, _OVER),
        Relation("B", "new", "P", None, _OVER),
        Relation("B", "new", "R", 4, _OVER),
    )
    assert (boxed.gaps, boxed.outcome) == (("unmeasured_relations",), "INSUFFICIENT")

    # 两个对象一起动：在新位上互为邻居，各按自己那一版的图形量。
    far = _shape("Q", 400, 430, editable=True)
    together = preview(
        Parent(_DIGEST, {**_FOUR, "Q": far}),
        _draft(_nudged(Q=_shape("Q", 404, 434, editable=True))),
        _FULL,
    )

    assert [item for item in together.relations if "Q" in (item.moved, item.neighbor)] == [
        Relation("B", "new", "Q", 193, _OVER),
        Relation("B", "original", "Q", 193, _OVER),
        Relation("Q", "new", "B", 193, _OVER),
        Relation("Q", "new", "R", 104, _OVER),
        Relation("Q", "original", "B", 193, _OVER),
        Relation("Q", "original", "R", 100, _OVER),
    ]
    assert together.outcome == "READY_TO_VERIFY"

    # 其余不依赖关系的硬阻碍。每一条单独出现时都是它自己。
    locked = _shape("B", 117, 207)
    cases = (
        (
            Parent(_DIGEST, {**_FOUR, "B": locked}),
            _draft({**_FOUR, "B": _shape("B", 121, 211)}),
            Blocker("not_editable", "B", None, "B is not editable"),
        ),
        (
            Parent(_DIGEST, _FOUR),
            _draft({**_FOUR, "B": _shape("B", 121, 211, layer=72, editable=True)}),
            Blocker("restamped", "B", None, "B changed more than its place"),
        ),
        (
            Parent(_DIGEST, _FOUR),
            _draft(_nudged(), bounds=Rect(0, 0, 200, 40)),
            Blocker(
                "out_of_bounds",
                "B",
                None,
                "new place of B leaves the permitted bounds",
            ),
        ),
        (
            Parent(_DIGEST, _FOUR),
            _draft({"A": _A, "C": _C, "B": _B}),
            Blocker("removed", "R", None, "R is missing from the draft"),
        ),
        (
            Parent(_DIGEST, _FOUR),
            _draft({**_FOUR, "X": _shape("X", 400, 420)}),
            Blocker("added", "X", None, "X is not in the parent"),
        ),
        (
            Parent(_DIGEST, _FOUR),
            _draft({**_FOUR, "B": _shape("B", 117, 197, editable=True)}),
            Blocker("deformed", "B", None, "B changed size"),
        ),
    )
    for case_parent, case_draft, blocker in cases:
        result = preview(case_parent, case_draft, _FULL)

        assert result.outcome == "LOCAL_BLOCKER", blocker.kind
        assert result.blockers == (blocker,)
        assert result.reason == blocker.detail
        assert _formal(result) == []

    # 请求本身不成立时拒绝：草稿不属于这份父图；图形的键与对象 ID 对不上，
    # 结果就对不上号；上限不能是负数。
    with pytest.raises(ValueError, match="not bound"):
        preview(
            Parent(_DIGEST, _FOUR), replace(_draft(_FOUR), parent_digest="x" * 64), _FULL
        )
    # 没挪位置、只改了层：也是一次变更，同样不许。
    relayered = preview(
        Parent(_DIGEST, _FOUR),
        _draft({**_FOUR, "B": _shape("B", 117, 207, layer=72, editable=True)}),
        _FULL,
    )

    assert relayered.changes == (
        Change("B", Rect(117, 0, 207, 18), Rect(117, 0, 207, 18)),
    )
    assert relayered.blockers == (
        Blocker("restamped", "B", None, "B changed more than its place"),
    )

    with pytest.raises(ValueError, match="object id"):
        preview(
            Parent(_DIGEST, {"B": _B, "k1": _A, "C": _C, "R": _R}), _draft(_FOUR), _FULL
        )
    with pytest.raises(ValueError, match="object id"):
        preview(
            Parent(_DIGEST, _FOUR),
            _draft({"k1": _A, "C": _C, "B": _B, "R": _R}),
            _FULL,
        )
    with pytest.raises(ValueError, match="negative"):
        Limits(relations=-1, objects=16)
    with pytest.raises(ValueError, match="negative"):
        Limits(relations=256, objects=-1)
