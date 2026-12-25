"""R09: route each call of a program to a tool, checked call by call."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pytest

from rsi_eda.actor.dispatch import (
    Binding,
    Call,
    Context,
    ToolChannel,
    ToolReply,
    Workspace,
    dispatch,
)
from rsi_eda.actor.interpreter import Limits as RunLimits
from rsi_eda.actor.interpreter import execute
from rsi_eda.actor.request import EditBasis
from rsi_eda.core.geometry import Rect
from rsi_eda.synthetic.pair import Grid
from rsi_eda.repair.initial import MarkerView
from rsi_eda.runtime.budget import Event, Ledger, Resource
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import Draft, Limits, Parent, draft_identity
from rsi_eda.tools.rules import RuleBundle, RuleEntry

_PARENT = "p" * 64
_LIMITS = Limits(relations=256, objects=12)
_SPACING: dict[str, object] = {
    "kind": "spacing",
    "interval": [0, 18],
    "targets": [["A", "C"], ["B"]],
}
# 正式检查才会用的词。回给程序的收据里一个都不该出现。
_FORMAL = ("PASSED", "FAILED", "REJECTED", "VERIFIED", "DRC")


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    *,
    editable: bool = False,
    protected: bool = False,
    source: str | None = None,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=71,
        datatype=3,
        bounds=Rect(x0, 0, x1, 18),
        editable=editable,
        protected=protected,
        source=source,
    )


# 设计 §7.2 的三矩形，外加右侧邻居 R。只有 B 获准编辑。
_FOUR = {
    "A": _shape("A", 0, 90),
    "C": _shape("C", 30, 88),
    "B": _shape("B", 117, 207, editable=True),
    "R": _shape("R", 215, 300),
}


@dataclass(frozen=True)
class _Report:
    verification_id: str
    report_sha256: str
    status: str
    reason: str
    markers: tuple[MarkerView, ...]


@dataclass(frozen=True)
class _Position:
    rule: str
    key: str
    bounds: Rect
    layer: int | None = 71
    datatype: int | None = 3
    multiplicity: int = 1


_REPORT = _Report(
    "v-1",
    "r" * 64,
    "VERIFIED",
    "",
    (_Position("S.1", "B@117", Rect(90, 0, 117, 18)),),
)
_RULES = RuleBundle("b" * 64, "v1", {"S.1": RuleEntry("spacing of at least 27", "DBU")})
_BINDING = Binding(
    run_id="run-1",
    task_id="task-1",
    revision=1,
    attempt_id=1,
    event_id="e-1",
    parent_digest=_PARENT,
)
_BASIS = EditBasis(
    target="S.1@B@117",
    checkpoint="spacing from A and C to B is 27",
    parameters={"B.delta": "rule S.1 minimum 27"},
    expected="spacing from A and C to B becomes 31",
    recheck=("spacing from B to R",),
)


def _kept(reply: ToolReply) -> dict[str, Any]:
    """The value of a reply that answered, as the program indexes it."""
    assert reply.outcome == "done", reply
    assert isinstance(reply.value, dict), reply
    return reply.value


def test_lock_draft() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    ledger = Ledger("task", {"preview": 1, "measure": 2, "drc": 1})
    context = Context(
        binding=_BINDING,
        ledger=ledger,
        work=work,
        limits=_LIMITS,
        basis=_BASIS,
        edits=True,
    )
    move = {"id": "B", "side": "right", "delta": 4}

    before = dispatch(context, Call(tool="measure", keywords=_SPACING))
    edited = dispatch(context, Call(tool="edit", keywords=move))
    after = dispatch(context, Call(tool="measure", keywords=_SPACING))
    verify = dispatch(context, Call(tool="verify"))
    again = dispatch(context, Call(tool="edit", keywords=move))

    assert _kept(before)["value"] == 27, before
    assert _kept(edited) == {"revision": "1", "moved": ["B"]}, edited
    measured = _kept(after)
    assert (measured["value"], measured["revision"]) == (31, "1"), after
    assert measured["parent_digest"] == _PARENT, after

    draft = work.draft
    assert draft is not None
    kept = _kept(verify)
    assert kept == {
        "locked": draft_identity(draft),
        "revision": "1",
        "parent_digest": _PARENT,
    }, verify
    assert not [word for word in _FORMAL if word in json.dumps([kept, verify.reason])]
    locked = work.locked
    assert isinstance(locked, Candidate)
    assert (locked.parent, locked.draft) == (work.parent, draft)
    assert locked.first.draft_digest == draft_identity(draft)
    assert (locked.first.kind, locked.first.outcome) == ("preview", "READY_TO_VERIFY")

    # 这次编辑到此为止：同一个程序再改就被拒，锁定的候选不变。
    assert again.outcome == "refused", again
    assert (work.locked, work.draft) == (locked, draft)

    step = ("reserved", "charged", "started", "completed")
    booked = [
        (event.request.event_id, event.request.resource, event.request.purpose, event.state)
        for event in ledger.events
    ]
    assert booked == [
        ("e-1#1", "measure", "measure", state) for state in step
    ] + [("e-1#3", "measure", "measure", state) for state in step] + [
        ("e-1#4", "preview", "verify", state) for state in step
    ], booked
    # 正式检查是 Runtime 的事：这里一次都没发起。
    assert ledger.balance("drc").charged == 0

    # 没有申请提交，父图原样。
    assert work.parent == Parent(_PARENT, _FOUR)
    assert _FOUR["B"].bounds == Rect(117, 0, 207, 18)


@dataclass
class _Skill:
    """A skill the test authorizes: it notes its targets, or breaks."""

    fail: BaseException | None = None
    answer: object = None
    ran: list[object] = field(default_factory=list)

    def repair(self, targets: object) -> object:
        self.ran.append(targets)
        if self.fail is not None:
            raise self.fail
        if self.answer is not None:
            return self.answer
        return {"repaired": list(cast(list[str], targets))}


_MOVE: dict[str, object] = {"id": "B", "side": "right", "delta": 4}
_SKILL: dict[str, object] = {"id": "s1", "targets": ["B"]}
_EDITING = (
    Call(tool="edit", keywords=_MOVE),
    Call(tool="undo"),
    Call(tool="reset"),
    Call(tool="run_experience", keywords=_SKILL),
)


def _context(
    work: Workspace, quotas: Mapping[Resource, int] | None = None, **changes: object
) -> tuple[Context, Ledger]:
    """A context free to edit with the basis above, and the ledger it books in."""
    ledger = Ledger(
        "task", quotas if quotas is not None else {"preview": 4, "measure": 4, "drc": 1}
    )
    options: dict[str, object] = dict(
        binding=_BINDING, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS, edits=True
    )
    options.update(changes)
    made = Context(**cast(Any, options))
    return made, made.ledger


def _refusing(context: Context, calls: tuple[Call, ...], why: str) -> None:
    """Every call is refused for ``why``, and says so."""
    for call in calls:
        reply = dispatch(context, call)
        assert (reply.outcome, why in reply.reason) == ("refused", True), (call.tool, reply)


def test_post_verify() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    ledger = Ledger("task", {"preview": 2, "measure": 2, "drc": 1})
    skill = _Skill()
    context = Context(
        binding=_BINDING,
        ledger=ledger,
        work=work,
        limits=_LIMITS,
        basis=_BASIS,
        edits=True,
        skills={"s1": skill},
    )
    dispatch(context, Call(tool="edit", keywords=_MOVE))
    dispatch(context, Call(tool="verify"))
    locked, history = work.locked, work.history

    # 验证之后，同一个程序继续改图、跑技能或再验都拒绝；候选和草稿原样。
    _refusing(context, (*_EDITING, Call(tool="verify")), "closed")
    assert (work.locked, work.history) == (locked, history)

    # Runtime 没接受这一稿：解锁后可以接着改，但绑定在另一份父图上的程序什么都不能做。
    work.reopen()
    assert work.locked is None and work.history == history
    stale = Context(
        binding=replace(_BINDING, parent_digest="q" * 64),
        ledger=ledger,
        work=work,
        limits=_LIMITS,
        basis=_BASIS,
        edits=True,
        skills={"s1": skill},
    )
    booked = len(ledger.events)
    _refusing(stale, (*_EDITING, Call(tool="verify"), Call(tool="inspect")), "stale parent")
    assert (work.history, skill.ran, len(ledger.events)) == (history, [], booked)

    # 技能默认关闭：没有明确授权就拒绝，授权了才跑。
    off = Context(
        binding=_BINDING, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS, edits=True
    )
    _refusing(off, (_EDITING[3],), "not authorized")
    given = _Skill()
    granted = {"s1": given}
    on = Context(
        binding=_BINDING,
        ledger=ledger,
        work=work,
        limits=_LIMITS,
        basis=_BASIS,
        edits=True,
        skills=granted,
    )
    assert dispatch(on, _EDITING[3]).value == {"repaired": ["B"]}
    # 授权在构造时就定下：事后往那张表里加，不算授权。
    granted["s2"] = _Skill()
    # 授权了一个技能，不等于授权了别的技能。
    other = Call(tool="run_experience", keywords={"id": "s2", "targets": ["B"]})
    _refusing(on, (other,), "not authorized")
    assert given.ran == [["B"]]

    # 工具出错只说出错的环节，不冒充几何结论。
    fragile = Context(
        binding=_BINDING,
        ledger=ledger,
        work=work,
        limits=_LIMITS,
        basis=_BASIS,
        edits=True,
        skills={"s1": _Skill(fail=ValueError("the skill broke"))},
    )
    broken = dispatch(fragile, _EDITING[3])
    assert (broken.outcome, broken.reason) == (
        "failed",
        "in s1: ValueError: the skill broke",
    ), broken

    # 验证里的预演自己出错：报出环节，不锁定，这次编辑还没结束。
    misfiled = Workspace(
        Parent(_PARENT, {"X": _shape("B", 117, 207, editable=True)}), _REPORT, _RULES
    )
    odd = Context(
        binding=_BINDING,
        ledger=Ledger("task", {"preview": 1}),
        work=misfiled,
        limits=_LIMITS,
        basis=replace(_BASIS, parameters={"X.delta": "rule S.1"}),
        edits=True,
    )
    move_x = {"id": "X", "side": "right", "delta": 4}
    assert dispatch(odd, Call(tool="edit", keywords=move_x)).outcome == "done"
    failed = dispatch(odd, Call(tool="verify"))
    assert (failed.outcome, failed.value) == ("failed", None), failed
    assert failed.reason.startswith("in the preview: ValueError:"), failed.reason
    assert (misfiled.locked, odd.closed) == (None, False)
    assert [event.state for event in odd.ledger.events] == [
        "reserved",
        "charged",
        "not_started",
    ]
    assert dispatch(odd, Call(tool="edit", keywords=move_x)).outcome == "done"


def test_verify_needs_an_edit() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work)

    early = dispatch(context, Call(tool="verify"))

    assert (early.outcome, "no edit" in early.reason) == ("refused", True), early
    assert (work.locked, ledger.events) == (None, ())


def test_nothing_changes_under_a_locked_candidate() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    first, _ = _context(work)
    dispatch(first, Call(tool="edit", keywords=_MOVE))
    dispatch(first, Call(tool="verify"))
    locked, history = work.locked, work.history

    # 另一个程序的阶段还开着，但锁定的候选下面不能换稿。
    second, _ = _context(work, skills={"s1": _Skill()})
    _refusing(second, (*_EDITING, Call(tool="verify")), "locked")
    assert (work.locked, work.history) == (locked, history)
    # 只读的调用照常，且不留账、不换走锁定的候选。
    assert dispatch(second, Call(tool="inspect")).outcome == "done"
    assert (work.locked is locked, second.closed, second.ledger.events) == (True, False, ())


def test_a_models_edits_are_off_unless_the_run_enables_them() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    off, ledger = _context(work, edits=False)
    _refusing(off, _EDITING, "not enabled")
    # 什么都不给的 Context：闸门是关着的。
    bare = Context(binding=_BINDING, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS)
    _refusing(bare, _EDITING, "not enabled")
    unbased, _ = _context(work, basis=None)
    _refusing(unbased, _EDITING, "no edit basis")
    # 打开闸门，依据仍然默认没有。
    opened = Context(binding=_BINDING, ledger=ledger, work=work, limits=_LIMITS, edits=True)
    _refusing(opened, _EDITING, "no edit basis")
    assert (work.draft, ledger.events) == (None, ())


def test_an_edit_changes_only_what_its_basis_names() -> None:
    free = _shape("D", 400, 480, editable=True)
    work = Workspace(Parent(_PARENT, {**_FOUR, "D": free}), _REPORT, _RULES)
    context, _ = _context(work)
    move = {"id": "D", "side": "left", "delta": 4}

    denied = dispatch(context, Call(tool="edit", keywords=move))

    assert (denied.outcome, denied.value) == ("refused", None), denied
    assert "basis" in denied.reason and "D" in denied.reason, denied.reason
    assert work.draft is None
    # 「BB.delta」没有点名 B。
    wider, _ = _context(work, basis=replace(_BASIS, parameters={"BB.delta": "rule S.1"}))
    _refusing(wider, (_EDITING[0],), "basis")


def test_a_shape_that_may_not_be_edited_stays() -> None:
    shapes = {**_FOUR, "P": _shape("P", 400, 480, editable=True, protected=True)}
    work = Workspace(Parent(_PARENT, shapes), _REPORT, _RULES)
    context, _ = _context(
        work,
        basis=replace(_BASIS, parameters={"A.delta": "r", "P.delta": "r", "B.delta": "r"}),
    )

    # 没获准的、受保护的、不存在的，都拒之门外并点名。
    nudged = {"id": "B", "side": "left", "delta": 1}
    kept_out = (("A", "A may not be edited"), ("P", "P may not be edited"), ("Z", "Z"))
    for name, why in kept_out:
        reply = dispatch(context, Call(tool="edit", keywords={**nudged, "id": name}))
        assert (reply.outcome, why in reply.reason) == ("refused", True), reply
    assert work.draft is None

    # 不成一次平移的参数。
    for bad in (
        {"id": "B", "side": "up", "delta": 1},
        {"id": "B", "side": "right", "delta": 0},
        {"id": "B", "side": "right", "delta": -4},
        {"id": "B", "side": "right", "delta": 4.0},
        {"id": "B", "side": "right", "delta": True},
        {"id": "B", "side": "right", "delta": "4"},
        {"id": 7, "side": "right", "delta": 4},
    ):
        reply = dispatch(context, Call(tool="edit", keywords=bad))
        assert reply.outcome == "refused", (bad, reply)
    assert work.draft is None


def test_a_shared_definition_moves_all_of_its_placements() -> None:
    places = (("V1", 0), ("V2", 300), ("V3", 600))
    via = {
        name: _shape(name, at, at + 10, editable=True, source="VIA/v1")
        for name, at in places
    }
    work = Workspace(Parent(_PARENT, via), _REPORT, _RULES)
    basis = replace(_BASIS, parameters={"V1.delta": "rule S.1"})
    context, _ = _context(work, basis=basis)
    move = {"id": "V1", "side": "right", "delta": 4}

    moved = dispatch(context, Call(tool="edit", keywords=move))

    assert _kept(moved) == {"revision": "1", "moved": ["V1", "V2", "V3"]}, moved
    assert [shape.bounds.x0 for shape in work.objects.values()] == [4, 304, 604]
    assert [shape.bounds.x0 for shape in work.parent.objects.values()] == [0, 300, 600]

    # 一个放置不许动，整个定义都不动。
    guarded = Workspace(
        Parent(
            _PARENT,
            {
                **via,
                "V3": _shape(
                    "V3", 600, 610, editable=True, protected=True, source="VIA/v1"
                ),
            },
        ),
        _REPORT,
        _RULES,
    )
    stopped, _ = _context(guarded, basis=basis)
    denied = dispatch(stopped, Call(tool="edit", keywords=move))
    assert (denied.outcome, denied.value) == ("refused", None), denied
    assert "V3" in denied.reason, denied.reason
    assert guarded.draft is None


def test_undo_and_reset_walk_back_the_history() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work)

    assert dispatch(context, Call(tool="undo")).outcome == "refused"
    dispatch(context, Call(tool="edit", keywords=_MOVE))
    dispatch(context, Call(tool="edit", keywords={"id": "B", "side": "right", "delta": 3}))
    newest = work.draft
    assert newest is not None and newest.objects["B"].bounds == Rect(124, 0, 214, 18)

    back = dispatch(context, Call(tool="undo"))
    assert _kept(back) == {"revision": "1"}, back
    standing = work.draft
    assert standing is not None and standing.objects["B"].bounds == Rect(121, 0, 211, 18)
    assert _kept(dispatch(context, Call(tool="undo"))) == {"revision": None}
    left: Draft | None = work.draft
    assert (left, work.history) == (None, ())
    assert dispatch(context, Call(tool="undo")).outcome == "refused"

    # 序号只增：撤销之后再改，不复用「2」。
    leftwards = {"id": "B", "side": "left", "delta": 2}
    again = dispatch(context, Call(tool="edit", keywords=leftwards))
    assert _kept(again) == {"revision": "3", "moved": ["B"]}, again
    newest = work.draft
    assert newest is not None and newest.objects["B"].bounds == Rect(115, 0, 205, 18)

    assert _kept(dispatch(context, Call(tool="reset"))) == {"revision": None}
    assert _kept(dispatch(context, Call(tool="reset"))) == {"revision": None}
    assert work.draft is None


def test_an_accepted_candidate_becomes_the_parent() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work)
    with pytest.raises(ValueError):
        work.accept(Parent("c" * 64, _FOUR), _REPORT)
    with pytest.raises(ValueError):
        work.reopen()

    dispatch(context, Call(tool="edit", keywords=_MOVE))
    dispatch(context, Call(tool="verify"))
    locked = work.locked
    assert locked is not None
    report = _Report("v-2", "s" * 64, "VERIFIED", "", ())

    work.accept(Parent("c" * 64, dict(locked.draft.objects)), report)

    assert work.parent.digest == "c" * 64 and work.parent.objects == locked.draft.objects
    assert (work.report, work.history, work.locked, work.draft) == (report, (), None, None)
    assert (work.attempts, work.lineage) == ((), ())
    # 旧父图上的程序、旧序号都失效；新父图上的编辑从 1 开始。
    _refusing(context, (*_EDITING, Call(tool="inspect")), "stale parent")
    with pytest.raises(ValueError):
        work.reopen()
    fresh, _ = _context(
        work, binding=replace(_BINDING, parent_digest="c" * 64, event_id="e-2")
    )
    assert _kept(dispatch(fresh, Call(tool="edit", keywords=_MOVE))) == {
        "revision": "1",
        "moved": ["B"],
    }


def test_a_call_the_task_cannot_pay_for_is_refused() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work, {"preview": 0, "measure": 0})
    dispatch(context, Call(tool="edit", keywords=_MOVE))

    verify = dispatch(context, Call(tool="verify"))
    measured = dispatch(context, Call(tool="measure", keywords=_SPACING))

    assert (verify.outcome, "preview" in verify.reason) == ("refused", True), verify
    assert (work.locked, context.closed) == (None, False)
    assert (measured.outcome, "measure" in measured.reason) == ("refused", True), measured
    booked = [
        (event.request.resource, event.request.event_id, event.state)
        for event in ledger.events
    ]
    assert booked == [
        ("preview", "e-1#2", "denied"),
        ("measure", "e-1#3", "denied"),
    ]


def _timed(ticks: list[float], quotas: Mapping[Resource, int] | None = None) -> Ledger:
    """A task ledger with one second in all, whose clock reads ``ticks`` in order."""
    return Ledger(
        "task",
        quotas if quotas is not None else {"preview": 1},
        seconds=1.0,
        clock=iter(ticks).__next__,
    )


def test_time_running_out_is_told_apart() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)

    # 轮到之前整题就到期：没有预留。
    over, ledger = _context(work, ledger=Ledger("task", {"preview": 1}, seconds=0.0))
    dispatch(over, Call(tool="edit", keywords=_MOVE))
    late = dispatch(over, Call(tool="verify"))
    assert (late.outcome, late.reason) == (
        "refused",
        "the task cannot pay for this call: time exhausted",
    )
    states = [(event.state, event.reason) for event in ledger.events]
    assert states == [("denied", "time exhausted")]
    assert ledger.balance("preview").remaining == 1

    # 预留之后、启动之前到期：取消，额度退回。
    waiting, ledger = _context(work, ledger=_timed([0.0, 0.0, 5.0]))
    dispatch(waiting, Call(tool="edit", keywords=_MOVE))
    never = dispatch(waiting, Call(tool="verify"))
    assert (never.outcome, never.reason) == (
        "refused",
        "the task ran out of time before this call: time exhausted",
    )
    assert [event.state for event in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("preview").remaining == 1
    assert (work.locked, waiting.closed) == (None, False)

    # 跑着的时候到期：算失败，说得出在哪一步。
    slow, ledger = _context(work, ledger=_timed([0.0, 0.0, 0.0, 0.0, 5.0]))
    dispatch(slow, Call(tool="edit", keywords=_MOVE))
    expired = dispatch(slow, Call(tool="verify"))
    assert (expired.outcome, expired.reason) == (
        "failed",
        "ran out of time in the preview: time exhausted",
    ), expired
    assert [event.state for event in ledger.events] == [
        "reserved",
        "charged",
        "started",
        "failed",
    ]
    assert work.locked is None

    # 测量跑着的时候到期：没有里层的环节可报。
    slow_measure, ledger = _context(
        work, ledger=_timed([0.0, 0.0, 0.0, 0.0, 5.0], {"measure": 1})
    )
    expired = dispatch(slow_measure, Call(tool="measure", keywords=_SPACING))
    assert (expired.outcome, expired.reason) == (
        "failed",
        "ran out of time: time exhausted",
    ), expired
    assert [event.state for event in ledger.events] == [
        "reserved",
        "charged",
        "started",
        "failed",
    ]


class _Odd(Exception):
    """An exception whose text cannot be read."""

    def __str__(self) -> str:
        raise ValueError("no text")


def test_a_tool_that_broke_says_where() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    leaving, _ = _context(work, skills={"s1": _Skill(fail=SystemExit(3))})
    unreadable, _ = _context(work, skills={"s1": _Skill(fail=_Odd())})

    # 退出口也被收住，不让它穿出通道。
    way_out = dispatch(leaving, _EDITING[3])
    assert (way_out.outcome, way_out.reason) == ("failed", "in s1: SystemExit: 3")
    assert dispatch(unreadable, _EDITING[3]).reason == "in s1: _Odd: "
    # 技能交回的不是数据，同样算它出错。
    loose, _ = _context(work, skills={"s1": _Skill(answer={"repaired": {"B"}})})
    assert dispatch(loose, _EDITING[3]).reason == "in s1: TypeError: set is not plain data"

    # 只读工具收不下的参数，出错的是那个工具。
    odd, ledger = _context(work, {"measure": 8, "preview": 4, "drc": 1})
    not_a_rule = "ValueError: a rule id is required: no path or deck may be offered"
    def measuring(kind: str, interval: object, targets: object) -> Call:
        return Call(
            tool="measure",
            keywords={"kind": kind, "interval": interval, "targets": targets},
        )

    both = [["C"], ["B"]]
    for call, why in (
        (
            measuring("spacing", [0, 18], [["C"], ["Z"]]),
            "ValueError: unknown shape reference: Z",
        ),
        (
            measuring("spacing", [18, 0], both),
            "ValueError: interval must have positive length",
        ),
        (
            measuring("width", "ab", [["B"]]),
            "ValueError: DBU coordinates must be integers",
        ),
        (
            measuring("area", [0, 18], both),
            "ValueError: unsupported measurement kind: area",
        ),
        (
            measuring("spacing", [0, 18], 5),
            "TypeError: 'int' object is not iterable",
        ),
        (
            Call(tool="inspect", keywords={"ref": "S.9@nowhere"}),
            "ValueError: unknown violation reference: S.9 nowhere",
        ),
        (
            Call(tool="inspect", keywords={"ref": "S.1@B@117", "offset": -1}),
            "ValueError: offset must not be negative",
        ),
        *(
            (Call(tool="rule", keywords={"rule_id": offered}), not_a_rule)
            for offered in ("rules.lydrc", 7)
        ),
    ):
        reply = dispatch(odd, call)
        assert (reply.outcome, reply.reason) == ("failed", why), call
    # 记账的那几次扣了额度，但一次都没启动；不记账的工具不留账。
    assert [(event.request.event_id, event.state) for event in ledger.events] == [
        (f"e-1#{number}", state)
        for number in range(1, 6)
        for state in ("reserved", "charged", "not_started")
    ]


def test_arguments_bind_by_position_or_by_name() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work, skills={"s1": _Skill()})

    assert _kept(dispatch(context, Call(tool="edit", arguments=("B", "right", 4)))) == {
        "revision": "1",
        "moved": ["B"],
    }
    mixed = Call(tool="edit", arguments=("B", "right"), keywords={"delta": 1})
    assert _kept(dispatch(context, mixed)) == {"revision": "2", "moved": ["B"]}
    ran = dispatch(context, Call(tool="run_experience", arguments=("s1", ["B"])))
    assert ran.value == {"repaired": ["B"]}

    # 多给、少给、重名、不存在的参数，都到不了工具。
    for call in (
        Call(tool="edit", arguments=("B", "right", 4, 5)),
        Call(tool="edit", arguments=("B", "right", 4), keywords={"delta": 1}),
        Call(tool="edit", keywords={"id": "B", "side": "right"}),
        Call(tool="edit", keywords={"id": "B", "side": "right", "delta": 1, "rule": "S.1"}),
        Call(tool="rule"),
        Call(tool="measure", keywords={"kind": "spacing"}),
        Call(tool="run_experience", keywords={"id": "s1"}),
        Call(tool="run_experience", keywords={"targets": ["B"]}),
        Call(tool="verify", arguments=(1,)),
        Call(tool="undo", keywords={"steps": 1}),
        Call(tool="preview", arguments=(1,)),
        Call(tool="inspect", keywords={"ref": "S.1@B@117"}, arguments=(5,)),
    ):
        reply = dispatch(context, call)
        assert (reply.outcome, call.tool in reply.reason) == ("refused", True), call
    assert len(work.history) == 2


def test_inspect_reads_what_stands_and_says_when_the_report_is_old() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work)

    index = _kept(dispatch(context, Call(tool="inspect")))

    assert index["geometry_version"] == _PARENT == index["report_geometry_version"]
    assert (index["stale_report"], index["rule_counts"], index["gaps"]) == (
        False,
        {"S.1": 1},
        [],
    )
    assert index["index"] == [
        {"location": "S.1@B@117", "multiplicity": 1, "bounds": [90, 0, 117, 18]}
    ]
    json.dumps(index)

    near = _kept(dispatch(context, Call(tool="inspect", arguments=("S.1@B@117",))))
    assert [(item["shape"]["object_id"], item["side"]) for item in near["items"]] == [
        ("A", "left"),
        ("B", "right"),
        ("C", None),
        ("R", None),
    ]
    assert near["items"][1]["shape"]["editable"] is True
    assert ledger.events == ()


def test_a_cursor_belongs_to_the_draft_it_was_made_on() -> None:
    many = {
        f"N{number:02d}": _shape(
            f"N{number:02d}", number * 20, number * 20 + 5, editable=number == 0
        )
        for number in range(14)
    }
    work = Workspace(Parent(_PARENT, many), _REPORT, _RULES)
    context, _ = _context(work, basis=replace(_BASIS, parameters={"N00.delta": "rule S.1"}))
    ref = "S.1@B@117"

    page = _kept(dispatch(context, Call(tool="inspect", keywords={"ref": ref})))
    assert (page["total"], page["truncated"]) == (14, True)
    cursor: dict[str, Any] = {
        "geometry_version": _PARENT,
        "report_sha256": "r" * 64,
        "ref": ref,
        "offset": 12,
    }
    assert page["cursor"] == cursor
    assert [item["shape"]["object_id"] for item in page["items"]] == [
        f"N{number:02d}" for number in range(12)
    ]
    rest = _kept(dispatch(context, Call(tool="inspect", arguments=(ref, cursor))))
    assert ([item["shape"]["object_id"] for item in rest["items"]], rest["cursor"]) == (
        ["N12", "N13"],
        None,
    )
    listed = {"ref": ["S.1", "B@117"], "offset": 12}
    by_list = _kept(dispatch(context, Call(tool="inspect", keywords=listed)))
    assert [item["shape"]["object_id"] for item in by_list["items"]] == ["N12", "N13"]
    # 游标准确对应另一份报告或另一个违例：同样拒收。
    for sent_back in (
        {"ref": ref, "offset": {**cursor, "report_sha256": "another report"}},
        {"ref": ref, "offset": {**cursor, "ref": "S.1@other"}},
    ):
        reply = dispatch(context, Call(tool="inspect", keywords=sent_back))
        assert (reply.outcome, "cursor" in reply.reason) == ("refused", True), sent_back
    # 游标的写法不对，到不了工具。
    wrong_cursors: list[dict[str, object]] = [
        {"ref": ref, "offset": {"geometry_version": _PARENT}},
        {"ref": ref, "offset": {**cursor, "offset": -1}},
        {"ref": ref, "offset": {**cursor, "extra": 1}},
        {"ref": ref, "offset": "12"},
        {"ref": ref, "offset": [12]},
    ]
    for keywords in wrong_cursors:
        reply = dispatch(context, Call(tool="inspect", keywords=keywords))
        assert (reply.outcome, "cursor" in reply.reason) == ("refused", True), keywords

    # 改过之后几何换了一份：旧游标说的是另一份草稿，拒收；报告对这份草稿是旧的。
    nudge = {"id": "N00", "side": "right", "delta": 1}
    moved = dispatch(context, Call(tool="edit", keywords=nudge))
    assert moved.outcome == "done", moved
    after = _kept(dispatch(context, Call(tool="inspect")))
    assert after["geometry_version"] == draft_identity(cast(Draft, work.draft))
    assert after["stale_report"] is True
    moved_to = _kept(dispatch(context, Call(tool="inspect", keywords={"ref": ref})))
    assert moved_to["items"][0]["shape"]["bounds"] == [1, 0, 6, 18]
    old = dispatch(context, Call(tool="inspect", keywords={"ref": ref, "offset": cursor}))
    assert (old.outcome, "cursor" in old.reason) == ("refused", True), old

    # 引用的写法不对，到不了工具。
    wrong_refs: list[dict[str, object]] = [
        {"ref": "S.1"},
        {"ref": "@B@117"},
        {"ref": "S.1@"},
        {"ref": ""},
        {"ref": 7},
        {"ref": ["S.1"]},
        {"ref": ["S.1", "B@117", "x"]},
        {"ref": ["S.1", 7]},
        {"ref": {"rule": "S.1", "key": "B@117"}},
    ]
    for keywords in wrong_refs:
        reply = dispatch(context, Call(tool="inspect", keywords=keywords))
        assert (reply.outcome, "ref" in reply.reason) == ("refused", True), keywords


def test_a_rule_is_read_from_the_bound_bundle() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work)

    text = _kept(dispatch(context, Call(tool="rule", keywords={"rule_id": "S.1"})))
    missing = _kept(dispatch(context, Call(tool="rule", arguments=("S.9",))))

    assert text == {
        "rule_id": "S.1",
        "entry": {"text": "spacing of at least 27", "unit": "DBU"},
        "bundle_sha256": "b" * 64,
        "version": "v1",
    }
    assert (missing["rule_id"], missing["entry"], missing["bundle_sha256"]) == (
        "S.9",
        None,
        "b" * 64,
    )
    assert ledger.events == ()


def test_an_explicit_preview_is_paid_for() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work, {"preview": 2})

    bare = dispatch(context, Call(tool="preview"))
    assert (bare.outcome, "no edit" in bare.reason) == ("refused", True), bare

    dispatch(context, Call(tool="edit", keywords=_MOVE))
    seen = _kept(dispatch(context, Call(tool="preview")))

    assert (seen["kind"], seen["outcome"], seen["revision"]) == (
        "preview",
        "READY_TO_VERIFY",
        "1",
    )
    assert seen["changes"] == [
        {"object_id": "B", "original": [117, 0, 207, 18], "new": [121, 0, 211, 18]}
    ]
    assert [
        (
            relation["moved"],
            relation["position"],
            relation["neighbor"],
            relation["gap"],
            relation["over"],
        )
        for relation in seen["relations"]
    ] == [
        ("B", "new", "A", 31, [0, 18]),
        ("B", "new", "C", 33, [0, 18]),
        ("B", "new", "R", 4, [0, 18]),
        ("B", "original", "A", 27, [0, 18]),
        ("B", "original", "C", 29, [0, 18]),
        ("B", "original", "R", 8, [0, 18]),
    ]
    json.dumps(seen)
    step = ("reserved", "charged", "started", "completed")
    assert [
        (event.request.resource, event.request.purpose, event.request.event_id, event.state)
        for event in ledger.events
    ] == [("preview", "preview", "e-1#3", state) for state in step]
    assert dispatch(context, Call(tool="verify")).outcome == "done"
    assert ledger.balance("preview").charged == 2
    # 每一笔账都回查得到题号、修订和尝试号；验证里的预演看的是同一份草稿、同一个视图。
    def whose(event: Event) -> tuple[object, ...]:
        return (
            event.request.run_id,
            event.request.task_id,
            event.request.revision,
            event.request.attempt_id,
        )

    assert [whose(event) for event in ledger.events] == [("run-1", "task-1", 1, 1)] * 8
    digests = [event.request.input_digest for event in ledger.events]
    assert len(set(digests[:4])) == 1 and digests[4:] == digests[:4]


_RUN = RunLimits(
    source_bytes=4096,
    nodes=1000,
    steps=500,
    depth=16,
    calls=16,
    values=200_000,
    seconds=60.0,
)


def test_a_program_reaches_the_tools_only_through_the_dispatcher() -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work, binding=replace(_BINDING, event_id="prog"))
    spacing = "measure(kind='spacing', interval=[0, 18], targets=[['A', 'C'], ['B']])"
    program = (
        f"gap = {spacing}\n"
        "edit('B', 'right', 27 - gap['value'] + 4)\n"
        f"again = {spacing}\n"
        "verify()\n"
        "edit('B', 'right', 1)\n"
    )

    result = execute(program, _RUN, ToolChannel(context))

    assert (result.outcome, result.reason.startswith("edit refused: ")) == ("REFUSED", True)
    assert "closed" in result.reason, result.reason
    assert [exchange.tool for exchange in result.exchanges] == [
        "measure",
        "edit",
        "measure",
        "verify",
        "edit",
    ]
    moved, measured = result.exchanges[1].reply, result.exchanges[2].reply
    assert moved.value == {"revision": "1", "moved": ["B"]}
    assert cast(dict[str, Any], measured.value)["value"] == 31
    locked = work.locked
    assert locked is not None and locked.draft.objects["B"].bounds == Rect(121, 0, 211, 18)
    assert [event.request.event_id for event in ledger.events] == (
        ["prog#1"] * 4 + ["prog#3"] * 4 + ["prog#4"] * 4
    )

    # 闸门默认关着：模型程序改不了图。提交、评分、文件、取属性的名字都到这儿被拒。
    other = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    shut, ledger = _context(other, binding=replace(_BINDING, event_id="shut"), edits=False)
    for source, tool in (
        ("edit('B', 'right', 4)\n", "edit"),
        ("undo()\n", "undo"),
        ("reset()\n", "reset"),
        ("run_experience(id='s1', targets=['B'])\n", "run_experience"),
    ):
        result = execute(source, _RUN, ToolChannel(shut))
        why = f"{tool} refused: edits are not enabled"
        assert (result.outcome, result.reason.startswith(why)) == ("REFUSED", True), result
    for name in ("submit", "score", "open", "__import__", "getattr", "eval"):
        result = execute(f"{name}()\n", _RUN, ToolChannel(shut))
        assert (result.outcome, result.reason) == (
            "REFUSED",
            f"{name} refused: {name} is not a tool",
        )
    assert (other.draft, other.locked, ledger.events) == (None, None, ())

    # 闸门关着不影响只读程序。
    reading = execute(
        "text = rule(rule_id='S.1')\nnear = inspect(ref='S.1@B@117')\n",
        _RUN,
        ToolChannel(shut),
    )
    assert (reading.outcome, reading.calls) == ("COMPLETED", 2), reading


def test_the_records_hold_what_they_say() -> None:
    given = {"id": "B"}
    call = Call(tool="edit", arguments=cast("tuple[object, ...]", ["B"]), keywords=given)
    given["id"] = "A"

    assert (call.arguments, call.keywords) == (("B",), {"id": "B"})
    with pytest.raises(TypeError):
        call.keywords["id"] = "A"  # type: ignore[index]
    with pytest.raises(ValueError):
        ToolReply(outcome="done", reason=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ToolReply(outcome="ok")  # type: ignore[arg-type]
    fields: dict[str, object] = dict(
        run_id="run-1", task_id="task-1", revision=1, attempt_id=1, event_id="e-1",
        parent_digest=_PARENT,
    )
    for blank in (
        {"run_id": " "},
        {"task_id": ""},
        {"revision": -1},
        {"revision": True},
        {"attempt_id": -1},
        {"event_id": ""},
        {"parent_digest": ""},
    ):
        with pytest.raises(ValueError):
            Binding(**{**fields, **blank})  # type: ignore[arg-type]
    # 换一份绑定或视图不等于换一个程序：Context 不是可以复制的记录，关着的阶段
    # 不会因为一份副本被悄悄打开。
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work)
    dispatch(context, Call(tool="edit", keywords=_MOVE))
    dispatch(context, Call(tool="verify"))
    with pytest.raises(TypeError):
        replace(cast(Any, context), limits=Limits(relations=256, objects=12))


def test_the_permitted_bounds_travel_with_every_draft() -> None:
    edge = Rect(0, 0, 210, 18)
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES, bounds=edge)
    context, _ = _context(work)

    dispatch(context, Call(tool="edit", keywords=_MOVE))
    receipt = dispatch(context, Call(tool="verify"))

    draft = work.draft
    locked = work.locked
    assert draft is not None and locked is not None and draft.bounds == edge
    # 预演看见越界也照样锁定：送不送正式检查由 Runtime 决定，回执里仍然没有裁决。
    assert (locked.first.outcome, [blocker.kind for blocker in locked.first.blockers]) == (
        "LOCAL_BLOCKER",
        ["out_of_bounds"],
    )
    assert _kept(receipt)["locked"] == draft_identity(draft)
    said = json.dumps([receipt.value, receipt.reason])
    assert not [word for word in _FORMAL if word in said]

    inside = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES, bounds=Rect(0, 0, 211, 18))
    context, _ = _context(inside)
    dispatch(context, Call(tool="edit", keywords=_MOVE))
    draft = inside.draft
    assert draft is not None and draft.bounds == Rect(0, 0, 211, 18)
    assert dispatch(context, Call(tool="verify")).outcome == "done"
    assert inside.locked is not None and inside.locked.first.outcome == "READY_TO_VERIFY"


def test_inspect_looks_as_far_as_the_run_s_limits_say() -> None:
    many = {
        f"N{number:02d}": _shape(f"N{number:02d}", number * 20, number * 20 + 5)
        for number in range(8)
    }
    work = Workspace(Parent(_PARENT, many), _REPORT, _RULES)
    narrow = Limits(relations=256, objects=3, neighborhood_dbu=50)
    context, _ = _context(work, limits=narrow)

    page = _kept(dispatch(context, Call(tool="inspect", keywords={"ref": "S.1@B@117"})))

    assert page["window"] == [40, -50, 167, 68]
    assert page["total"] == 6
    assert [item["shape"]["object_id"] for item in page["items"]] == ["N02", "N03", "N04"]
    assert page["cursor"] is not None and page["cursor"]["offset"] == 3


_TOOL_ARGS: dict[str, dict[str, object]] = {
    "inspect": {"ref": "S.1@B@117"},
    "rule": {"rule_id": "S.1"},
    "measure": _SPACING,
    "preview": {},
    "edit": _MOVE,
    "undo": {},
    "reset": {},
    "run_experience": _SKILL,
    "verify": {},
}


@pytest.mark.parametrize("tool", sorted(_TOOL_ARGS))
def test_every_tool_the_design_names_is_routed(tool: str) -> None:
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work, skills={"s1": _Skill()})
    assert dispatch(context, Call(tool="edit", keywords=_MOVE)).outcome == "done"

    reply = dispatch(context, Call(tool=tool, keywords=_TOOL_ARGS[tool]))

    assert (reply.outcome, "is not a tool" in reply.reason) != ("refused", True), reply
    # 只有 verify 会锁定候选。
    assert (work.locked is not None) == (tool == "verify"), (tool, work.locked)


def test_a_draft_too_large_to_name_is_reported_not_raised() -> None:
    # 一次够大的平移之后，草稿的身份算不出来。要看它的工具报失败并说出环节，
    # 不把异常甩出通道；记账的调用不记账；撤销之后一切照常。
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, ledger = _context(work)
    far = {"id": "B", "side": "right", "delta": 10 ** 5000}
    assert dispatch(context, Call(tool="edit", keywords=far)).outcome == "done"

    reply = dispatch(context, Call(tool="inspect"))

    assert (reply.outcome, reply.value) == ("failed", None), reply
    # 3.11 起的话是「Exceeds the limit (4300 digits)」，3.10 的是「(4300) for integer …」。
    too_big = "ValueError: Exceeds the limit (4300"
    assert reply.reason.startswith(too_big), reply.reason
    booked = dispatch(context, Call(tool="preview"))
    assert (booked.outcome, booked.reason) == ("failed", reply.reason), booked
    assert ledger.events == ()
    assert dispatch(context, Call(tool="undo")).outcome == "done"
    assert dispatch(context, Call(tool="inspect")).outcome == "done"

    # 经解释器也一样：程序的结果说得出是哪个工具、什么原因。
    result = execute(
        "edit(id='B', side='right', delta=10 ** 5000)\npage = inspect()\n",
        _RUN,
        ToolChannel(context),
    )
    assert (result.outcome, result.reason.startswith(
        "inspect failed: ValueError: Exceeds the limit (4300"
    )) == ("FAILED", True), result


def test_undo_and_reset_keep_every_attempt() -> None:
    # 「清除旧草稿验证许可，保留所有尝试记录」：撤销和重置收回的只是路径。
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work)
    for delta in (4, 3):
        move = {"id": "B", "side": "right", "delta": delta}
        assert dispatch(context, Call(tool="edit", keywords=move)).outcome == "done"

    dispatch(context, Call(tool="undo"))

    assert [draft.revision for draft in work.attempts] == ["1", "2"]
    assert [draft.objects["B"].bounds.x0 for draft in work.attempts] == [121, 124]

    assert dispatch(context, Call(tool="reset")).outcome == "done"

    assert [draft.revision for draft in work.attempts] == ["1", "2"]
    assert (work.history, work.draft) == ((), None)


def test_a_locked_candidate_carries_the_drafts_that_made_it() -> None:
    # 「下一次送验必须明确对应的父图和完整编辑历史」。
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    context, _ = _context(work)
    for move in (_MOVE, {"id": "B", "side": "right", "delta": 3}):
        dispatch(context, Call(tool="edit", keywords=move))
    dispatch(context, Call(tool="undo"))
    dispatch(context, Call(tool="edit", keywords={"id": "B", "side": "left", "delta": 1}))
    path = work.history

    assert dispatch(context, Call(tool="verify")).outcome == "done"

    locked = work.locked
    assert locked is not None
    assert [draft.revision for draft in work.lineage] == ["1", "3"]
    assert (work.lineage[-1] is locked.draft, work.lineage[0].parent_digest) == (
        True,
        _PARENT,
    )
    assert (work.lineage, work.history) == (path, path)
    assert [draft.revision for draft in work.attempts] == ["1", "2", "3"]
    # Runtime 退回之后可以接着改，已送验的那一份随之放下。
    work.reopen()
    assert (work.lineage, work.locked) == ((), None)


def test_a_booking_says_which_geometry_it_looked_at() -> None:
    # 预演和测量的账目要对得到确切的草稿和视图，不只对得到视图。
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    narrow = Limits(relations=256, objects=12)
    near = {"id": "B", "side": "right", "delta": 1}
    context, ledger = _context(work, {"preview": 8, "measure": 4}, limits=narrow)
    wider = Limits(relations=256, objects=12, neighborhood_dbu=400)
    wide, _ = _context(work, ledger=ledger, limits=wider)
    dispatch(context, Call(tool="edit", keywords=_MOVE))
    seen = Call(tool="preview")
    measured = Call(tool="measure", keywords=_SPACING)
    calls = [
        dispatch(context, seen),
        dispatch(context, seen),
        dispatch(wide, seen),
        dispatch(context, measured),
    ]
    assert dispatch(context, Call(tool="edit", keywords=near)).outcome == "done"
    calls += [
        dispatch(context, seen),
        dispatch(context, Call(tool="verify")),
        dispatch(context, measured),
    ]

    assert [reply.outcome for reply in calls] == ["done"] * len(calls)
    digests = [event.request.input_digest for event in ledger.events]
    assert len(digests) == 4 * len(calls)
    booked = digests[::4]
    # 同一份草稿、同一个视图：预演、测量、验证里的预演记成一样；
    # 换了草稿，或换了视图：不一样。
    assert booked[0] == booked[1] == booked[3], booked
    assert len({booked[0], booked[2], booked[4]}) == 3, booked
    assert booked[4] == booked[5] == booked[6], booked


_GRID = Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact")
_FLAT = (("B", "TOP", "rect"),)


@pytest.fixture(scope="module")
def isolated_runtime() -> None:
    from rsi_eda.actor.isolated_worker import worker_available

    if not worker_available():
        pytest.skip("external evidence requires the pinned local R08 worker")


@pytest.mark.usefixtures("isolated_runtime")
def test_model_edit_lease_and_lock() -> None:
    from rsi_eda.actor import dispatch as runtime
    from rsi_eda.actor.request import Program
    from rsi_eda.synthetic.pair import Grant

    grant = Grant(owner="TOP", definition="rect", layer=71, datatype=3,
                  action="translate_x", placements=("B",))
    bound = replace(_BINDING, batch_id="batch", snapshot="c" * 64)
    scope = runtime.EditScope(bound, (_BASIS.target,), (grant,), 5, _GRID, flat=_FLAT)
    ledger = Ledger("task", {"preview": 1})
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    ctx = Context(binding=bound, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS)
    program = Program(source="d = 2 + 2\nedit('B', 'translate_x', d)\nverify()", basis=_BASIS)
    ran = runtime.run_bound_edit(ctx, scope, program, _RUN)
    assert ran.lock and ran.execution.isolation and ran.execution.isolation.reaped
    assert ran.lock.worker_id == ran.execution.isolation.worker_id
    assert ran.lock.binding == bound and ran.lock.grant == grant
    assert (ran.lock.role, ran.lock.kind, ran.lock.delta) == ("B", "translate_x", 4)
    assert work.locked and ran.lock.draft == draft_identity(work.locked.draft)
    assert work.locked.draft.objects["B"].bounds == Rect(121, 0, 211, 18)
    assert work.parent.objects["B"].bounds == Rect(117, 0, 207, 18)
    assert ledger.balance("preview").completed == 1
    assert all(e.request.task_id == bound.task_id and e.request.batch_id == "batch"
               and e.request.purpose == "verify" for e in ledger.events)


@pytest.mark.usefixtures("isolated_runtime")
def test_model_edit_denies_stale_or_unisolated_and_late() -> None:
    from rsi_eda.actor.dispatch import EditScope, run_bound_edit
    from rsi_eda.actor.request import Program
    from rsi_eda.synthetic.pair import Grant

    bound = replace(_BINDING, batch_id="batch", snapshot="c" * 64)
    grant = Grant(owner="TOP", definition="rect", layer=71, datatype=3,
                  action="translate_x", placements=("B",))
    scope = EditScope(bound, (_BASIS.target,), (grant,), 5, _GRID, flat=_FLAT)
    edit = "edit('B', 'translate_x', 4)"
    for binding, source, credits, cost in (
        (bound, edit, 1, 0),
        (bound, edit + "\nverify()\n" + edit, 1, 1),
        (bound, edit + "\nverify()\nrun_experience('unknown', [])", 1, 1),
        (bound, edit + "\nverify()", 0, 0),
        (replace(bound, snapshot="x"), edit, 1, 0),
        (replace(bound, task_id="other"), edit, 1, 0),
        (replace(bound, parent_digest="new"), edit, 1, 0),
        (bound, edit + "\n" + edit, 1, 0),
        (bound, "verify()", 1, 0),
    ):
        work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
        ledger = Ledger("task", {"preview": credits}, seconds=0 if source == edit and binding == bound else 10)
        ctx = Context(binding=binding, ledger=ledger, work=work, limits=_LIMITS,
                      basis=_BASIS, edits=True)
        program = Program(source=source, basis=_BASIS if "edit" in source else None)
        ran = run_bound_edit(ctx, scope, program, _RUN)
        assert not ran.lock and ran.execution.program.outcome == "REFUSED", ran
        assert len(work.attempts) <= 1 and ledger.balance("preview").charged == cost
        assert work.parent.objects["B"].bounds == Rect(117, 0, 207, 18)
        if source == edit:
            assert not work.attempts
        if cost:
            assert work.locked and work.locked.draft is work.draft
        else:
            assert not work.locked
    legacy = Context(binding=bound, ledger=ledger, work=work, limits=_LIMITS,
                     basis=_BASIS, edits=True)
    assert dispatch(legacy, Call(tool="edit", arguments=("B", "right", 4))).outcome == "refused"
    assert not work.attempts


@pytest.mark.usefixtures("isolated_runtime")
def test_model_source_edge_all_placements() -> None:
    from rsi_eda.actor.dispatch import EditScope, run_bound_edit
    from rsi_eda.actor.request import Program
    from rsi_eda.synthetic.pair import Grant
    from rsi_eda.wide.transfer import Copy, Hierarchy, Member, map_hierarchy

    from rsi_eda.block.permissions import BlockPolicy

    policy = BlockPolicy(frozenset({(20, 251)}), "VIA")
    source = "BLOCK_LOCKED_LAYERS = [(20, 251)]\nVIA_CELL_PREFIX = 'VIA'"
    binding = replace(_BINDING, batch_id="batch", snapshot="d" * 64)
    for fault in ("d05", "stale", "", "protected", "partial", "delta", "source", "bounds", "missing"):
        layer, datatype = (71, 3) if fault == "d05" else (20, 0)
        pad = Member("VIA", "pad", layer, datatype, ((0, 0), (12, 0), (12, 14), (0, 14)))
        wall = Member("TOP", "wall", 20, 0, ((0, 0), (2, 0), (2, 2), (0, 2)))
        cut = Member("VIA", "cut", 21, 0, ((4, 4), (8, 4), (8, 8), (4, 8)))
        hierarchy = Hierarchy("TOP", 1000, (pad, wall) if fault == "d05" else (pad, wall, cut),
                              (Copy("VIA", 1, False, 40, 0), Copy("VIA", 0, True, 90, 40)), ())
        mapping = map_hierarchy(hierarchy)
        grant = Grant(owner="VIA", definition="pad", action="move_edge", layer=layer,
                      datatype=datatype, placements=("B", "remote"))
        scope = EditScope(binding, (_BASIS.target,), (grant,), 5, _GRID, placements=mapping,
                          policy=policy, policy_source=source)
        a = ObjectView("B", layer, datatype, Rect(26, 0, 40, 12), "VIA/pad", "i0001", editable=True)
        b = ObjectView("remote", layer, datatype, Rect(90, 26, 102, 40), "VIA/pad", "i0002",
                       editable=True, protected=fault == "protected")
        if fault == "stale":
            b = replace(b, bounds=Rect(90, 25, 102, 40))
        objects = {"B": a, "remote": b}
        work = Workspace(Parent(_PARENT, objects), _REPORT, _RULES,
                         bounds=Rect(0, 0, 120, 40 if fault == "bounds" else 50))
        ctx = Context(binding=binding, ledger=Ledger("task", {"preview": 1}), work=work,
                      limits=_LIMITS, basis=_BASIS)
        chosen = scope
        if fault == "partial":
            chosen = replace(scope, grants=(replace(grant, placements=("B",)),))
        if fault == "source":
            chosen = replace(scope, grants=(replace(grant, owner="other"),))
        if fault == "missing":
            chosen = replace(scope, placements=None)
        step = 6 if fault == "delta" else 4
        program = Program(source=f"edit('B', 'move_right', {step})\nverify()", basis=_BASIS)
        result = run_bound_edit(ctx, chosen, program, _RUN)
        if fault:
            assert not result.lock and not work.attempts and not ctx.ledger.events, fault
        else:
            assert result.lock and work.locked, result
            assert work.locked.draft.objects["B"].bounds == Rect(26, 0, 44, 12)
            assert work.locked.draft.objects["remote"].bounds == Rect(90, 26, 102, 44)
        assert work.parent.objects == {"B": a, "remote": b}


@pytest.mark.usefixtures("isolated_runtime")
def test_model_rejects_wrong_flat_identity() -> None:
    from rsi_eda.actor.dispatch import EditScope, run_bound_edit
    from rsi_eda.actor.request import Program
    from rsi_eda.synthetic.pair import Grant

    bound = replace(_BINDING, batch_id="batch", snapshot="c" * 64)
    correct = Grant(owner="TOP", definition="rect", layer=71, datatype=3,
                    action="translate_x", placements=("B",))
    for grant, obj in (
        (replace(correct, owner="other"), _FOUR["B"]),
        (replace(correct, definition="via"), _FOUR["B"]),
        (replace(correct, placements=("B", "B")), _FOUR["B"]),
        (correct, replace(_FOUR["B"], instance="i0001")),
    ):
        scope = EditScope(bound, (_BASIS.target,), (grant,), 5, _GRID, flat=_FLAT)
        work = Workspace(Parent(_PARENT, {**_FOUR, "B": obj}), _REPORT, _RULES)
        ledger = Ledger("task", {"preview": 1})
        ctx = Context(binding=bound, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS)
        program = Program(source="edit('B','translate_x',4)\nverify()", basis=_BASIS)
        ran = run_bound_edit(ctx, scope, program, _RUN)
        assert not ran.lock and not work.attempts and not ledger.events


@pytest.mark.usefixtures("isolated_runtime")
def test_expired_preview_is_final_before_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event as Signal, current_thread, Thread
    from rsi_eda.actor import dispatch as runtime
    from rsi_eda.actor.request import Program
    from rsi_eda.synthetic.pair import Grant
    from rsi_eda.tools.preview import PreviewResult, preview as original

    release = Signal()
    callers: list[Thread] = []

    def blocked(parent: Parent, draft: Draft, limits: Limits) -> PreviewResult:
        callers.append(current_thread())
        assert release.wait(10)
        return original(parent, draft, limits)

    monkeypatch.setattr(runtime, "preview", blocked)
    bound = replace(_BINDING, batch_id="batch", snapshot="c" * 64)
    grant = Grant(owner="TOP", definition="rect", layer=71, datatype=3,
                  action="translate_x", placements=("B",))
    scope = runtime.EditScope(bound, (_BASIS.target,), (grant,), 5, _GRID, flat=_FLAT)
    ledger = Ledger("task", {"preview": 1}, seconds=20)
    work = Workspace(Parent(_PARENT, _FOUR), _REPORT, _RULES)
    ctx = Context(binding=bound, ledger=ledger, work=work, limits=_LIMITS, basis=_BASIS)
    program = Program(source="edit('B', 'translate_x', 4)\nverify()", basis=_BASIS)
    try:
        ran = runtime.run_bound_edit(ctx, scope, program, replace(_RUN, seconds=1))
        sealed = ledger.events
        assert callers and ran.lock is None and ran.execution.isolation and ran.execution.isolation.reaped
        assert [e.state for e in sealed] == ["reserved", "charged", "started", "failed"]
    finally:
        release.set()
        for thread in callers:
            thread.join(2)
    assert not callers[0].is_alive() and ledger.events == sealed and work.locked is None
