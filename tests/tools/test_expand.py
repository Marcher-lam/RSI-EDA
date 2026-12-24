"""R06: look further where a preview fell short, and stop when nothing new appears."""

from collections.abc import Mapping
from dataclasses import replace

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.runtime.budget import Charge, Ledger, Resource, reserve
from rsi_eda.tools import expand as expansion
from rsi_eda.tools.expand import (
    CONDITIONS,
    Budget,
    Candidate,
    Condition,
    Query,
    Round,
    expand,
)
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import (
    Blocker,
    Draft,
    Limits,
    Parent,
    PreviewResult,
    Relation,
    preview,
    window_gap,
)

_DIGEST = "p" * 64
_OVER = Interval(0, 18)
_FULL = Limits(relations=256, objects=16)
_RIGHT = window_gap("right")


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    y0: int = 0,
    y1: int = 18,
    *,
    layer: int = 71,
    editable: bool = False,
    protected: bool = False,
    source: str | None = None,
    instance: str | None = None,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=layer,
        datatype=3,
        bounds=Rect(x0, y0, x1, y1),
        editable=editable,
        protected=protected,
        source=source,
        instance=instance,
    )


def _candidate(
    parent: dict[str, ObjectView],
    draft: dict[str, ObjectView],
    limits: Limits,
    settled: frozenset[Condition] = frozenset(CONDITIONS),
) -> Candidate:
    """A candidate locked with the preview of exactly this draft."""
    accepted = Parent(_DIGEST, parent)
    isolated = Draft(parent_digest=_DIGEST, revision="rev-2", objects=draft)
    return Candidate(accepted, isolated, preview(accepted, isolated, limits), settled)


def _charge() -> Charge:
    """The caller's event identity. Its resource and purpose are not the ones used."""
    return Charge(
        resource="measure",
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id="e-7",
        purpose="expand",
    )


def _budget(quotas: Mapping[Resource, int], reach_dbu: int = 10_000) -> Budget:
    """A budget booked in a fresh task ledger."""
    return Budget(Ledger("task", quotas), _charge(), reach_dbu)


def _book_drc(ledger: Ledger) -> None:
    """What the caller does when it actually sends a candidate for verification."""
    permit = reserve(ledger, replace(_charge(), resource="drc", event_id="sent"))
    permit.start(lambda timeout: None)
    permit.complete()


# 同一共享定义 VIA/p0 的两个放置：近处的 B 和 1400 DBU 外的 B2。
_B = _shape("B", 117, 207, editable=True, source="VIA/p0", instance="i0001")
_B2 = _shape("B2", 1517, 1607, editable=True, source="VIA/p0", instance="i0002")
# 两个放置的新位右侧 201 DBU 处各有一个不可编辑的同层邻居。
_FAR = _shape("FAR", 908, 1000)
_FAR2 = _shape("FAR2", 2308, 2400)
# B 的原位右侧 201 DBU 处还有一个：原位邻域的右缘在 407，差 1 DBU 看不到它。
_OLD = _shape("OLD", 408, 416)
# 另一层上一个标着可编辑却受保护的对象：补查看得到它，它仍然不可编辑。
_GUARD = _shape("GUARD", 940, 960, layer=72, editable=True, protected=True)
_SHARED = {"B": _B, "B2": _B2, "FAR": _FAR, "FAR2": _FAR2, "OLD": _OLD, "GUARD": _GUARD}
_SHARED_MOVED = {
    "B": replace(_B, bounds=Rect(617, 0, 707, 18)),
    "B2": replace(_B2, bounds=Rect(2017, 0, 2107, 18)),
    "FAR": _FAR,
    "FAR2": _FAR2,
    "OLD": _OLD,
    "GUARD": _GUARD,
}

# 设计 §7.2 的三矩形加右侧邻居，B 获准编辑并右移 4。
_A = _shape("A", 0, 90)
_C = _shape("C", 30, 88)
_B_NEAR = _shape("B", 117, 207, editable=True)
_R = _shape("R", 215, 300)
_FOUR = {"A": _A, "C": _C, "B": _B_NEAR, "R": _R}
_NUDGED = {**_FOUR, "B": replace(_B_NEAR, bounds=Rect(121, 0, 211, 18))}
_CUT = Limits(relations=5, objects=16)


def _with_crowd(count: int, step: int = 6, stack: int = 1) -> dict[str, ObjectView]:
    """Same-layer neighbours just east of B's new place."""
    return {
        f"n{index:03d}": _shape(
            f"n{index:03d}",
            230 + step * (index % (count // stack)),
            236 + step * (index % (count // stack)),
        )
        for index in range(count)
    }


def test_remote_gap() -> None:
    # B 右移 500，新位越出了原位邻域的边缘；同一共享定义的远端放置 B2 随定义
    # 一起右移。初始预演报出“向右触窗”这个缺口，原位和新位各有看不到的邻居。
    limits = Limits(relations=256, objects=16, min_spacing_dbu=250)
    candidate = _candidate(_SHARED, _SHARED_MOVED, limits)

    assert candidate.first.outcome == "INSUFFICIENT"
    assert candidate.first.gaps == (_RIGHT,)
    assert candidate.first.relations == ()

    books = Ledger("task", {"preview": 2, "drc": 1})
    seen = expand(
        candidate,
        (Query(_RIGHT, 400), Query(_RIGHT, 400)),
        Budget(books, _charge(), 10_000),
    )

    assert seen.outcome == "LOCAL_BLOCKER"
    assert seen.reason == "gap 201 at the new place is below 250"
    assert seen.blockers == (
        Blocker("spacing", "B", "FAR", "gap 201 at the new place is below 250"),
        Blocker("spacing", "B2", "FAR2", "gap 201 at the new place is below 250"),
    )
    assert (seen.exit_reason, seen.gaps, seen.unsettled, seen.formal_checks) == (
        "blocker",
        (),
        (),
        0,
    )
    # 原位和新位都向右补查过，第二轮不再执行。新位上的两个邻居和原位上的那一个、
    # 它们所在的层、各自间距成立的区间和三条关系，都是这一轮新增的证据。
    view = Limits(relations=256, objects=16, min_spacing_dbu=250, further=(0, 400, 0, 0))
    assert seen.rounds == (
        Round(
            gap=_RIGHT,
            side="right",
            reach_dbu=400,
            limits=view,
            cursor=(4, 3),
            layers=((71, 3), (72, 3)),
            objects_added=("FAR", "FAR2", "GUARD", "OLD"),
            ranges_added=(_OVER,),
            relations_added=(
                Relation("B", "new", "FAR", 201, _OVER),
                Relation("B", "original", "OLD", 201, _OVER),
                Relation("B2", "new", "FAR2", 201, _OVER),
            ),
            gaps_left=(),
        ),
    )
    assert seen.limits == view

    # 这一轮补查作为一次显式预演入账并完成，请求带着这一轮的视图；正式检查没动。
    stamp = f"{candidate.first.draft_digest[:12]}#1:{view.digest[:12]}"
    assert [
        (event.request.resource, event.request.event_id, event.request.purpose)
        for event in books.events
    ] == [("preview", f"e-7:{stamp}", "expand:reaches_window_right")] * 4
    assert {event.request.input_digest for event in books.events} == {view.digest}
    assert [event.state for event in books.events] == [
        "reserved",
        "charged",
        "started",
        "completed",
    ]
    assert books.balance("drc").charged == 0

    # 候选没有再动一次：草稿原样，身份与预演时相同；获准编辑的还是那两个放置。
    # 补查看到的 FAR、FAR2、OLD 并不因此变得可编辑；GUARD 虽然标着可编辑，
    # 它受保护，照样不可编辑。
    assert dict(candidate.draft.objects) == _SHARED_MOVED
    assert (seen.draft_digest, seen.revision, seen.parent_digest) == (
        candidate.first.draft_digest,
        "rev-2",
        _DIGEST,
    )
    assert seen.editable == ("B", "B2")

    # 补查只对预演报告的缺口执行：向左触窗、关系被截都不是这份预演的缺口，
    # 这两条查询不执行，也不记账。
    unmatched = expand(
        candidate,
        (Query(window_gap("left"), 400), Query("relations_truncated")),
        _budget({"preview": 2}),
    )

    assert (unmatched.outcome, unmatched.exit_reason, unmatched.rounds) == (
        "INSUFFICIENT",
        "queries_exhausted",
        (),
    )
    assert (unmatched.gaps, unmatched.formal_checks) == ((_RIGHT,), 1)


def test_no_progress() -> None:
    # B 右移 300，恰好探到原位邻域的右缘。只向外看 100 还看不到头：这一轮没有
    # 新证据就停，第二条查询不再执行；缺口还在，要靠一次正式检查去覆盖。
    far_nudge = {**_FOUR, "B": replace(_B_NEAR, bounds=Rect(417, 0, 507, 18))}
    reaching = _candidate(_FOUR, far_nudge, _FULL)

    assert reaching.first.gaps == (_RIGHT,)

    stalled = expand(
        reaching,
        (Query(_RIGHT, 100), Query(_RIGHT, 200)),
        _budget({"preview": 2}),
    )

    assert (stalled.outcome, stalled.exit_reason, stalled.reason) == (
        "INSUFFICIENT",
        "no_progress",
        "observation incomplete",
    )
    assert (stalled.gaps, stalled.formal_checks, stalled.unsettled) == ((_RIGHT,), 1, ())
    assert len(stalled.rounds) == 1
    assert (stalled.rounds[0].objects_added, stalled.rounds[0].relations_added) == ((), ())
    assert stalled.rounds[0].gaps_left == (_RIGHT,)

    # 看够了头缺口就消失：虽然没有多出对象或关系，这不算原地打转。
    resolved = expand(reaching, (Query(_RIGHT, 200),), _budget({"preview": 1}))

    assert (resolved.outcome, resolved.exit_reason, resolved.gaps) == (
        "READY_TO_VERIFY",
        "",
        (),
    )
    assert (resolved.formal_checks, resolved.rounds[0].gaps_left) == (0, ())

    # 候选在预演之后又变了：旧证据作废，既不沿用它的缺口，也不沿用它的可送验。
    cut = _candidate(_FOUR, _NUDGED, _CUT)
    moved_again = replace(
        cut.draft,
        objects={**_NUDGED, "B": replace(_B_NEAR, bounds=Rect(125, 0, 215, 18))},
    )
    stale = expand(
        replace(cut, draft=moved_again),
        (Query("relations_truncated"),),
        _budget({"preview": 2, "drc": 1}),
    )

    assert (stale.outcome, stale.exit_reason, stale.formal_checks) == (
        "INSUFFICIENT",
        "candidate_changed",
        0,
    )
    assert (stale.gaps, stale.unsettled, stale.blockers) == ((), (), ())
    assert (stale.rounds, stale.editable) == ((), ())
    assert stale.reason == "the candidate changed after the preview"
    # 报回的是眼前这版草稿的身份（与直接预演这版草稿所得的相同），不是旧预演的。
    repreviewed = preview(cut.parent, moved_again, cut.first.limits)
    assert stale.draft_digest == repreviewed.draft_digest
    assert stale.draft_digest != cut.first.draft_digest

    # 许可范围、revision、父图的标签或内容，任一个变了都算候选变了。
    for altered in (
        replace(cut, draft=replace(cut.draft, bounds=Rect(0, 0, 150, 18))),
        replace(cut, draft=replace(cut.draft, revision="rev-3")),
        replace(cut, parent=Parent("x" * 64, _FOUR)),
        replace(cut, parent=Parent(_DIGEST, {**_FOUR, "X": _shape("X", 400, 420)})),
    ):
        changed = expand(altered, (), _budget({"drc": 1}))
        assert (changed.outcome, changed.exit_reason) == (
            "INSUFFICIENT",
            "candidate_changed",
        )

    # 旧预演里的硬阻碍同样不作数：候选换了，得重新预演。
    pin = _shape("PIN", 200, 230, protected=True)
    pressed = _candidate({**_FOUR, "PIN": pin}, {**_NUDGED, "PIN": pin}, _FULL)

    assert pressed.first.outcome == "LOCAL_BLOCKER"

    relabelled = expand(
        replace(pressed, draft=replace(pressed.draft, revision="rev-3")),
        (Query(_RIGHT, 400),),
        _budget({"preview": 2, "drc": 1}),
    )

    assert relabelled.outcome == "INSUFFICIENT"
    assert relabelled.exit_reason == "candidate_changed"
    assert (relabelled.blockers, relabelled.rounds) == ((), ())

    # 缺授权或连通：即使几何上的缺口都能交给正式检查、账本也负担得起，也不送验。
    partly = _candidate(
        _FOUR, _NUDGED, _CUT, frozenset({"protection", "integrity"})
    )

    unproven = expand(partly, (), _budget({"drc": 1}))

    assert (unproven.outcome, unproven.gaps, unproven.formal_checks) == (
        "INSUFFICIENT",
        ("relations_truncated",),
        1,
    )
    assert unproven.unsettled == ("authorization", "connectivity")

    loose = _candidate(
        _FOUR,
        _NUDGED,
        _FULL,
        frozenset({"authorization", "protection", "integrity"}),
    )

    unhooked = expand(loose, (), _budget({"drc": 1}))

    assert (unhooked.outcome, unhooked.gaps, unhooked.unsettled) == (
        "INSUFFICIENT",
        (),
        ("connectivity",),
    )
    assert unhooked.reason == "observation incomplete"

    # 候选已变时同样照实报出没核实的条件；作废预演的视图不再随结果报出。
    gone = expand(replace(partly, draft=moved_again), (), _budget({"drc": 1}))

    assert (gone.outcome, gone.exit_reason) == ("INSUFFICIENT", "candidate_changed")
    assert gone.unsettled == ("authorization", "connectivity")
    assert (gone.limits, stale.limits) == (None, None)

    # 四项都已核实、也没有缺口：不必补查，可以直接送验，不占任何额度。
    quiet = Ledger("task", {"preview": 1, "drc": 1})
    clean = expand(
        _candidate(_FOUR, _NUDGED, _FULL), (), Budget(quiet, _charge(), 0)
    )

    assert (clean.outcome, clean.exit_reason, clean.gaps) == ("READY_TO_VERIFY", "", ())
    assert (clean.formal_checks, clean.rounds, clean.reason) == (0, (), "")
    assert quiet.events == ()

    # 预演已经看到确切硬阻碍：不必再查，直接淘汰，也不记一次预演。
    watched = Ledger("task", {"preview": 1, "drc": 1})
    vetoed = expand(pressed, (Query(_RIGHT, 400),), Budget(watched, _charge(), 0))

    assert (vetoed.outcome, vetoed.exit_reason, vetoed.blockers, vetoed.rounds) == (
        "LOCAL_BLOCKER",
        "blocker",
        pressed.first.blockers,
        (),
    )
    assert watched.events == ()

    # 被淘汰的候选不依赖任何正式检查，哪怕预演还留着没看完的缺口；补查那一轮
    # 才发现的阻碍也一样。
    tight = _candidate(
        _FOUR, _NUDGED, Limits(relations=1, objects=16, min_spacing_dbu=50)
    )

    assert (tight.first.outcome, tight.first.gaps) == (
        "LOCAL_BLOCKER",
        ("relations_truncated",),
    )

    blocked = expand(tight, (Query("relations_truncated"),), _budget({"preview": 1}))

    assert (blocked.outcome, blocked.exit_reason, blocked.rounds) == (
        "LOCAL_BLOCKER",
        "blocker",
        (),
    )
    assert (blocked.gaps, blocked.formal_checks) == (("relations_truncated",), 0)

    late_block = _candidate(
        _SHARED, _SHARED_MOVED, Limits(relations=1, objects=16, min_spacing_dbu=250)
    )
    found = expand(late_block, (Query(_RIGHT, 400),), _budget({"preview": 1}))

    assert (found.outcome, found.exit_reason, len(found.rounds)) == (
        "LOCAL_BLOCKER",
        "blocker",
        1,
    )
    assert (found.gaps, found.formal_checks) == (("relations_truncated",), 0)


def test_booked_in_the_task_ledger() -> None:
    # 关系上限 5 而 B 的关系有 6 组：剩下那条只有完整 DRC 才能覆盖。翻一页就把
    # 它补上，缺口消失；翻关系时对象上限不动。
    cut = _candidate(_FOUR, _NUDGED, _CUT)

    assert cut.first.gaps == ("relations_truncated",)

    turned = expand(cut, (Query("relations_truncated"),), _budget({"preview": 1}))

    assert (turned.outcome, turned.exit_reason, turned.gaps, turned.formal_checks) == (
        "READY_TO_VERIFY",
        "",
        (),
        0,
    )
    assert turned.rounds[0].relations_added == (
        Relation("B", "original", "R", 8, _OVER),
    )
    # 对象 R 早已枚举，这一轮只多出它的关系：它所在的层照样记下来。
    assert turned.rounds[0].layers == ((71, 3),)
    assert turned.rounds[0].limits == Limits(relations=261, objects=16)
    assert turned.rounds[0].cursor == (3, 6)

    # 预演额度用尽，一次都没查：缺口还在，报观测不足。账本里留下一条被拒的记录。
    empty = Ledger("task", {"preview": 0})
    spent = expand(cut, (Query("relations_truncated"),), Budget(empty, _charge(), 0))

    assert (spent.outcome, spent.exit_reason, spent.formal_checks) == (
        "INSUFFICIENT",
        "budget",
        1,
    )
    assert (spent.gaps, spent.rounds) == (("relations_truncated",), ())
    assert [(event.request.resource, event.state) for event in empty.events] == [
        ("preview", "denied")
    ]
    assert empty.balance("preview").charged == 0

    # 余下的缺口只有完整 DRC 能覆盖，而账本里有一次正式检查：允许送验。这只是
    # 许可，不发起也不预留；这不等于通过，正式 DRC 若新增位置仍由 G2 拒绝。
    ledger = Ledger("task", {"drc": 1})
    afforded = expand(cut, (), Budget(ledger, _charge(), 0))

    assert (afforded.outcome, afforded.exit_reason, afforded.gaps) == (
        "READY_TO_VERIFY",
        "queries_exhausted",
        ("relations_truncated",),
    )
    assert (afforded.formal_checks, ledger.events) == (1, ())

    # 调用方真的把候选送去检查并计费之后，那一次就不再负担得起。
    _book_drc(ledger)

    again = expand(cut, (), Budget(ledger, _charge(), 0))

    assert (again.outcome, again.exit_reason, again.formal_checks) == (
        "INSUFFICIENT",
        "queries_exhausted",
        1,
    )

    # 范围也有预算：一次要看 400 而总共只许 300，查之前就停，不记账。
    shared = _candidate(_SHARED, _SHARED_MOVED, _FULL)

    short = expand(
        shared, (Query(_RIGHT, 400),), _budget({"preview": 2}, reach_dbu=300)
    )

    assert (short.outcome, short.exit_reason, short.rounds) == (
        "INSUFFICIENT",
        "budget",
        (),
    )
    assert short.gaps == (_RIGHT,)

    # 分两步各看 200：第一步在预算内执行，第二步超了就停。
    stepped = expand(
        shared,
        (Query(_RIGHT, 200), Query(_RIGHT, 200)),
        _budget({"preview": 2}, reach_dbu=300),
    )

    assert (stepped.outcome, stepped.exit_reason) == ("INSUFFICIENT", "budget")
    assert len(stepped.rounds) == 1
    assert stepped.rounds[0].gaps_left == (_RIGHT,)


def test_failed_round_reports_the_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    # 重新预演时工具出错：不是几何违规，要说清是哪一环失败，账本记为未发起。
    cut = _candidate(_FOUR, _NUDGED, _CUT)
    books = Ledger("task", {"preview": 1})

    def broken(parent: Parent, draft: Draft, limits: Limits) -> PreviewResult:
        raise RuntimeError("tool broke")

    monkeypatch.setattr(expansion, "preview", broken)
    failed = expand(cut, (Query("relations_truncated"),), Budget(books, _charge(), 0))

    assert (failed.outcome, failed.exit_reason, failed.blockers) == (
        "INSUFFICIENT",
        "failed",
        (),
    )
    assert "round 1" in failed.reason and "tool broke" in failed.reason
    # 失败的这一轮什么也没得出：只带着首次预演已知的缺口，不依赖任何正式检查。
    assert (failed.rounds, failed.gaps, failed.formal_checks) == (
        (),
        ("relations_truncated",),
        0,
    )
    balance = books.balance("preview")
    assert (balance.charged, balance.not_started) == (1, 1)

    # 出错时不带信息，也说得清是什么错了。
    def nameless(parent: Parent, draft: Draft, limits: Limits) -> PreviewResult:
        raise RuntimeError()

    monkeypatch.setattr(expansion, "preview", nameless)
    terse = expand(cut, (Query("relations_truncated"),), _budget({"preview": 1}))

    assert (terse.outcome, terse.exit_reason) == ("INSUFFICIENT", "failed")
    assert "RuntimeError" in terse.reason


def test_time_running_out_is_a_budget_stop() -> None:
    # 名额预留到了，但轮到发起时任务的时限已过：这是预算用尽，不是工具故障。
    cut = _candidate(_FOUR, _NUDGED, _CUT)
    ticks = iter([0.0, 5.0, 11.0])
    ledger = Ledger(
        "task", {"preview": 1}, seconds=10.0, clock=lambda: next(ticks, 99.0)
    )

    late = expand(cut, (Query("relations_truncated"),), Budget(ledger, _charge(), 0))

    assert (late.outcome, late.exit_reason, late.rounds) == (
        "INSUFFICIENT",
        "budget",
        (),
    )
    assert [(event.request.resource, event.state) for event in ledger.events] == [
        ("preview", "reserved"),
        ("preview", "cancelled"),
    ]
    assert ledger.balance("preview").charged == 0


def test_pages_objects_and_relations_separately() -> None:
    # 对象上限 12 而 B 新位东侧有 30 个邻居。翻对象时关系上限不动；两轮各翻一页，
    # 每轮只记各自新增的那几个，翻完缺口消失。
    crowd = _with_crowd(30)
    paged = _candidate(
        {**_FOUR, **crowd}, {**_NUDGED, **crowd}, Limits(relations=256, objects=12)
    )

    assert paged.first.gaps == ("objects_truncated",)

    twice = expand(
        paged,
        (Query("objects_truncated"), Query("objects_truncated")),
        _budget({"preview": 2}),
    )

    assert (twice.outcome, twice.exit_reason, twice.gaps) == ("READY_TO_VERIFY", "", ())
    assert [len(item.objects_added) for item in twice.rounds] == [12, 9]
    assert [item.limits for item in twice.rounds] == [
        Limits(relations=256, objects=24),
        Limits(relations=256, objects=36),
    ]
    assert [item.cursor for item in twice.rounds] == [(24, 48), (33, 66)]
    names = [name for item in twice.rounds for name in item.objects_added]
    assert len(set(names)) == len(names) == 21

    # 只够翻一页：第二轮被预算拦下，对象仍没枚举完。
    tired = expand(
        paged,
        (Query("objects_truncated"), Query("objects_truncated")),
        _budget({"preview": 1}),
    )

    assert (tired.outcome, tired.exit_reason) == ("INSUFFICIENT", "budget")
    assert len(tired.rounds) == 1
    assert tired.rounds[0].gaps_left == ("objects_truncated",)

    # 关系多到要翻两页：B 的新位和原位各有 A、C、R 和 260 个邻居，共 526 组。
    many = _with_crowd(260, step=1, stack=2)
    stacked = _candidate(
        {**_FOUR, **many}, {**_NUDGED, **many}, Limits(relations=256, objects=512)
    )

    assert (stacked.first.relations_total, stacked.first.truncated_at) == (
        526,
        ("new", "original"),
    )

    paged_relations = expand(
        stacked,
        (Query("relations_truncated"), Query("relations_truncated")),
        _budget({"preview": 2}),
    )

    assert (paged_relations.outcome, paged_relations.gaps) == ("READY_TO_VERIFY", ())
    assert [len(item.relations_added) for item in paged_relations.rounds] == [256, 14]
    assert [item.layers for item in paged_relations.rounds] == [((71, 3),), ((71, 3),)]
    assert [item.cursor for item in paged_relations.rounds] == [(263, 512), (263, 526)]
    seen_relations = [
        relation
        for item in paged_relations.rounds
        for relation in item.relations_added
    ]
    assert len(set(seen_relations)) == len(seen_relations) == 270


def test_round_records_layers_and_ranges() -> None:
    # 一轮里新增的关系落在几层、各自在哪个区间成立，都记下来。
    via = _shape("V", 117, 137, editable=True, layer=70)
    far_via = _shape("FARV", 908, 938, 4, 10, layer=70)
    layered = _candidate(
        {"B": _B_NEAR, "V": via, "FAR": _FAR, "FARV": far_via},
        {
            "B": replace(_B_NEAR, bounds=Rect(617, 0, 707, 18)),
            "V": replace(via, bounds=Rect(617, 0, 637, 18)),
            "FAR": _FAR,
            "FARV": far_via,
        },
        _FULL,
    )

    assert layered.first.gaps == (_RIGHT,)

    seen = expand(layered, (Query(_RIGHT, 400),), _budget({"preview": 1}))

    assert seen.outcome == "READY_TO_VERIFY"
    assert seen.rounds[0].layers == ((70, 3), (71, 3))
    assert seen.rounds[0].ranges_added == (Interval(0, 18), Interval(4, 10))
    assert seen.rounds[0].relations_added == (
        Relation("B", "new", "FAR", 201, _OVER),
        Relation("V", "new", "FARV", 271, Interval(4, 10)),
    )
    # 一起动的 B 和 V 互为邻居，所以枚举到 4 个对象；它们不同层，只有 2 条关系。
    assert seen.rounds[0].cursor == (4, 2)


def test_refuses_malformed_requests() -> None:
    # 没有哪种查询能补这个缺口；翻页不带距离；定向扩窗要带正的距离；范围预算
    # 不为负；条件的名字必须认得。
    with pytest.raises(ValueError, match="no query fills"):
        Query("unmeasured_relations")
    with pytest.raises(ValueError, match="paging"):
        Query("objects_truncated", 100)
    with pytest.raises(ValueError, match="positive"):
        Query(_RIGHT, 0)
    with pytest.raises(ValueError, match="reach_dbu"):
        _budget({"preview": 1}, reach_dbu=-1)
    with pytest.raises(ValueError, match="unknown condition"):
        _candidate(
            _FOUR,
            _NUDGED,
            _FULL,
            frozenset({"connectivty"}),  # type: ignore[arg-type]
        )
