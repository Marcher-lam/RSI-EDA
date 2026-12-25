"""R07: decode what the Actor returned into a request the Runtime can check."""

import ast
import warnings
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import pytest

from rsi_eda.actor.request import (
    EditBasis,
    Part,
    Phase,
    Program,
    ProgramRequest,
    Refused,
    decode,
)

Json = Mapping[str, object]
_SOURCE = "rule M1.S.1 minimum 27 minus measured 23"
_RECHECK = ("spacing to R at B's new right edge", "via V1 coverage under B")
_PARTS = ("target", "checkpoint", "parameters", "expected", "recheck")
_QUERY = "gap = measure(kind='spacing')\nrule(rule_id='M1.S.1')\ninspect(ref='R@10')\n"
_EDIT = "edit(id='B', side='right', delta=4)\npreview()\n"
_SKILL = "run_experience(id='E7', targets=['R@10'])\n"
_BASIS: Json = {
    "target": "R@10",
    "checkpoint": "B right edge at 207",
    "parameters": {"B.delta": _SOURCE},
    "expected": "spacing at R@10 becomes 27",
    "recheck": list(_RECHECK),
}
_BASIS_AFTER_DECODE = EditBasis(
    target="R@10",
    checkpoint="B right edge at 207",
    parameters={"B.delta": _SOURCE},
    expected="spacing at R@10 becomes 27",
    recheck=_RECHECK,
)
_BARE = EditBasis(
    target="R@10",
    checkpoint="B right edge at 207",
    parameters={},
    expected="spacing at R@10 becomes 27",
    recheck=(),
)
_DROP = object()
_PHASES: tuple[Phase, ...] = ("act", "submit")


def _response(
    program: object = _QUERY,
    basis: Json | None = None,
    references: list[str] | None = None,
    submit: bool | None = None,
) -> dict[str, object]:
    """A response the way a model returns it: plain decoded JSON."""
    response: dict[str, object] = {"program": program}
    if basis is not None:
        response["edit"] = basis
    if references is not None:
        response["references"] = references
    if submit is not None:
        response["submit"] = submit
    return response


def _with_basis(**overrides: object) -> dict[str, object]:
    """An edit program whose basis carries ``overrides``; ``_DROP`` removes a part."""
    basis: dict[str, object] = dict(_BASIS)
    for name, value in overrides.items():
        if value is _DROP:
            basis.pop(name)
        else:
            basis[name] = value
    return _response(_EDIT, basis=basis)


def _refuses(response: object, part: Part, *mentioned: str, phase: Phase = "act") -> None:
    """Refused: it says where and why, and carries nothing that could advance."""
    request = decode(response, phase)
    assert request.kind == "refused", (response, request)
    assert request.part == part, (response, request.reason)
    for word in mentioned:
        assert word in request.reason, (response, request.reason)
    carried = (request.program, request.references, request.submit)
    assert carried == (None, (), False), response


# The two rebuilders below hand a record values of the wrong type on purpose,
# to see the record refuse them; that is the one place the types are bent.
def _rebuilt(request: ProgramRequest, **changes: object) -> ProgramRequest:
    """The request rebuilt with some fields replaced by anything at all."""
    return replace(request, **cast(dict[str, Any], changes))


def _basis_with(part: str, value: object) -> EditBasis:
    """The decoded basis rebuilt with one part replaced by anything at all."""
    return replace(_BASIS_AFTER_DECODE, **cast(dict[str, Any], {part: value}))


def test_stop_or_query() -> None:
    # 停止有理由。
    stopped = decode({"stop": "目标已全部消除"}, "act")

    assert stopped == ProgramRequest(
        kind="stop",
        part=None,
        reason="目标已全部消除",
        program=None,
        references=(),
        submit=False,
    )

    # 只读查询没有编辑预期，照样解析；程序原文一字不改，被调用的名字从语法树读出来。
    query = decode(_response(), "act")

    assert query == ProgramRequest(
        kind="query",
        part=None,
        reason="",
        program=Program(source=_QUERY),
        references=(),
        submit=False,
    )
    assert query.program is not None
    assert query.program.calls == frozenset({"measure", "rule", "inspect"})

    # 编辑保留目标、检查点、拟改对象与参数来源、预期变化、复查项和建议引用。
    edited = decode(_response(_EDIT, basis=_BASIS, references=["E7"]), "act")

    assert edited == ProgramRequest(
        kind="edit",
        part=None,
        reason="",
        program=Program(source=_EDIT, basis=_BASIS_AFTER_DECODE),
        references=("E7",),
        submit=False,
    )
    assert edited.program is not None
    assert edited.program.calls == frozenset({"edit", "preview"})

    # 解析之后模型那份内容再怎么变，请求不受影响。
    parameters = {"B.delta": _SOURCE}
    recheck = list(_RECHECK)
    cited = ["E7"]
    basis: Json = {**_BASIS, "parameters": parameters, "recheck": recheck}
    request = decode(_response(_EDIT, basis=basis, references=cited), "act")
    parameters["B.delta"] = "changed afterwards"
    recheck.append("changed afterwards")
    cited.append("changed afterwards")

    assert request == edited

    # 直接构造的依据同样不与调用方共用那份参数来源，拿到之后也改不动。
    sources = {"B.delta": _SOURCE}
    kept = EditBasis(
        target="R@10",
        checkpoint="B right edge at 207",
        parameters=sources,
        expected="spacing at R@10 becomes 27",
        recheck=_RECHECK,
    )
    sources["B.delta"] = "changed afterwards"

    assert kept == _BASIS_AFTER_DECODE
    with pytest.raises(TypeError):
        cast(dict[str, str], kept.parameters)["B.delta"] = "changed afterwards"

    # 申请和验收分开：请求里只有提交申请，没有候选通过或被接受的字段。
    # 建议引用只在请求上记一次：依据的五项里没有它的位置。
    assert {field.name for field in fields(ProgramRequest)} == {
        "kind",
        "part",
        "reason",
        "program",
        "references",
        "submit",
    }
    assert {field.name for field in fields(EditBasis)} == set(_PARTS)
    assert {field.name for field in fields(Program)} == {"source", "basis", "calls"}


def test_inline_submit() -> None:
    # 程序内申请提交：submit 不是工具，只能是与程序并列的顶层布尔字段。
    for inside in (
        "submit()\n",
        "verify()\nsubmit()\n",
        "runtime.submit()\n",
        "if gap < 27:\n    submit()\n",
    ):
        _refuses(_response(inside, basis=_BASIS), "program", "submit", "not a tool")

    # 缺编辑依据：改图的四种调用都要依据，没有就拒绝，并点明要的是依据。
    for call in ("edit(id='B', side='right', delta=4)", "undo()", "reset()", _SKILL):
        _refuses(_response(f"{call}\n"), "edit basis", "basis")
    for part in _PARTS:
        _refuses(_with_basis(**{part: _DROP}), "edit basis", part)

    # 依据里有名无实同样不算：文字是空白或 null；改对象的调用还必须写明改哪个对象、
    # 参数从哪来，以及事后复查什么。
    for part, blank in (
        ("target", ""),
        ("target", None),
        ("checkpoint", "  "),
        ("checkpoint", None),
        ("expected", ""),
        ("expected", None),
        ("parameters", {}),
        ("parameters", None),
        ("recheck", []),
        ("recheck", None),
    ):
        _refuses(_with_basis(**{part: blank}), "edit basis", part)

    # 复查项得是名单：一个裸字符串、空名字或别的类型都不算。
    for badly in ("spacing", [""], 7, [None]):
        _refuses(_with_basis(recheck=badly), "edit basis", "recheck")

    # 撤销和复位没有拟改对象，参数来源和复查项可以为空。
    for call in ("undo", "reset"):
        reverted = decode(
            _response(f"{call}()\n", basis={**_BASIS, "parameters": {}, "recheck": []}),
            "act",
        )

        assert reverted == ProgramRequest(
            kind="edit",
            part=None,
            reason="",
            program=Program(source=f"{call}()\n", basis=_BARE),
            references=(),
            submit=False,
        )

    # 只读程序不带编辑预期：程序里没有任何改图的调用，硬塞一份依据也拒绝。
    _refuses(_response(basis=_BASIS), "edit basis", "no edit")

    # 非布尔的顶层 submit：写在哪个阶段、写成什么，都拒绝。
    for offered in ("yes", 1, None, ["true"]):
        malformed: Json = {"submit": offered}
        for phase in _PHASES:
            _refuses(malformed, "submit", "boolean", phase=phase)
    with_program: Json = {"program": _EDIT, "edit": _BASIS, "submit": "yes"}
    _refuses(with_program, "submit", "boolean")


def test_program_is_read_not_run(tmp_path: Path) -> None:
    # 程序是受控 Python 源码。认的是被调用的名字：直接写、带前缀、藏在分支里都算；
    # 注释、字符串和赋值里的那个词不算。
    for editing in (
        "tools.edit(id='B')\n",
        "if gap < 27:\n    edit(id='B')\n",
        "for side in ('left', 'right'):\n    edit(id='B')\n",
    ):
        _refuses(_response(editing), "edit basis", "basis")
    for harmless in (
        "# submit() is not a tool\ninspect(ref='R@10')\n",
        "note = 'call submit() here'\ninspect(ref='R@10')\n",
        "submit = verify\ninspect(ref='R@10')\n",
    ):
        assert decode(_response(harmless), "act").kind == "query", harmless

    # 读不了的不收：不是文字、空白、语法错、缩进错；原因带上出错的地方。
    for unreadable in (7, ["edit"], "", "  ", "def (:\n", "  inspect(ref='R@10')\n"):
        _refuses(_response(unreadable), "program")
    _refuses(
        _response("inspect(ref='R@10')\n  rule(rule_id='M1.S.1')\n"), "program", "line 2"
    )

    # 解析器抛什么都被收成拒绝，不逃出 decode：空字节、孤立代理项、过深的括号。
    for hostile in (
        "inspect(ref='R\x00@10')\n",
        "note = '\ud800'\ninspect(ref='R@10')\n",
        "(" * 1000 + ")" * 1000,
    ):
        _refuses(_response(hostile), "program")
    # 过长的表达式：3.11 起解析器递归过深而读不了，3.10 读得了；无论哪种，不逃出 decode。
    endless = decode(_response(" + ".join(["gap"] * 20000)), "act")
    assert isinstance(endless, ProgramRequest)

    # 只读不跑：程序里写了会落地的东西，解析之后什么都没发生；
    # 字符串里过时的转义是解释器执行时的事，这里既不拒绝也不替它告警。
    canary = tmp_path / "touched"
    touching = f"open('{canary}', 'w').write('x')\n"

    assert decode(_response(touching), "act").kind == "query"
    assert not canary.exists()
    with warnings.catch_warnings():
        warnings.simplefilter("error", (SyntaxWarning, DeprecationWarning))
        loose = decode(_response("note = '\\d'\ninspect(ref='R@10')\n"), "act")
    assert loose.kind == "query"


def test_edit_tools_are_called_by_name() -> None:
    # 改图工具的名字——直接写的、挂在对象上的——只能用来调用。赋给别的名字、放进容器、
    # 当参数传、在三元里选、重新赋值、只取不调：改图的那一下就不在调用的位置上，
    # 依据管不到它，一律拒绝；带不带依据都一样：拒绝的是程序这一处，点出名字和行号。
    for aliased in (
        "f = edit\nf(id='B', side='right', delta=4)\n",
        "tools = [edit]\nwhile True:\n    tools[0](id='B')\n",
        "apply(edit, id='B')\n",
        "(edit if gap < 27 else inspect)(ref='R@10')\n",
        "r = reset\nr()\n",
        "run = run_experience\nrun(id='E7')\n",
        "edit = 5\ninspect(ref='R@10')\n",
        "t = tools.edit\nt(id='B', side='right', delta=4)\n",
        "tool = log.edit\ninspect(ref='R@10')\n",
    ):
        _refuses(_response(aliased), "program", "written name")
        _refuses(_response(aliased, basis=_BASIS), "program", "written name")
    for name in ("edit", "undo", "reset", "run_experience"):
        _refuses(_response(f"f = {name}\nf()\n"), "program", name)
    _refuses(
        _response("inspect(ref='R@10')\nf = reset\nf()\n"), "program", "reset", "line 2"
    )

    # 挂在对象上的调用位置仍然是调用：带了依据就收。
    namespaced = "tools.edit(id='B', side='right', delta=4)\n"
    assert decode(_response(namespaced, basis=_BASIS), "act") == ProgramRequest(
        kind="edit",
        part=None,
        reason="",
        program=Program(source=namespaced, basis=_BASIS_AFTER_DECODE),
        references=(),
        submit=False,
    )

    # 只是名字撞上了、并没有拿来改图的，不受影响：关键字参数、别的名字。
    for untouched in (
        "inspect(ref='R@10')\n",
        "measure(kind='spacing', edit='B')\n",
        "submit = verify\ninspect(ref='R@10')\n",
    ):
        assert decode(_response(untouched), "act").kind == "query", untouched


def test_skill_call_is_an_edit() -> None:
    # 技能只会改图（§9.2.3），所以调用技能的程序和改图的程序一样带依据。
    skilled = decode(_response(_SKILL, basis=_BASIS, references=["E3"]), "act")

    assert skilled == ProgramRequest(
        kind="edit",
        part=None,
        reason="",
        program=Program(source=_SKILL, basis=_BASIS_AFTER_DECODE),
        references=("E3",),
        submit=False,
    )

    # 「模型引用」与「程序里调用的技能」各记各的：前者是 references，后者是 calls。
    assert skilled.program is not None
    assert skilled.program.calls == frozenset({"run_experience"})
    assert skilled.references == ("E3",)
    citing = decode(_response(references=["E7"]), "act")
    assert citing.references == ("E7",)
    assert citing.program is not None
    assert citing.program.calls == frozenset({"measure", "rule", "inspect"})

    # 改对象的调用同理：技能的依据也要写明对象与参数来源、事后复查什么。
    bare: Json = {**_BASIS, "parameters": {}, "recheck": []}
    _refuses(_response(_SKILL, basis=bare), "edit basis", "parameters", "recheck")


def test_phases() -> None:
    # submit 是与程序并列的顶层字段：跟着程序一起提，或到了提交阶段再单独提。
    together = decode(_response(_EDIT, basis=_BASIS, submit=True), "act")

    assert together == ProgramRequest(
        kind="edit",
        part=None,
        reason="",
        program=Program(source=_EDIT, basis=_BASIS_AFTER_DECODE),
        references=(),
        submit=True,
    )
    asked = decode({"submit": True}, "submit")

    assert asked == ProgramRequest(
        kind="submit",
        part=None,
        reason="",
        program=None,
        references=(),
        submit=True,
    )

    # 提交阶段只做决定：可以申请、可以不申请、可以停下，不再接受新的程序和依据。
    declined = decode({"submit": False}, "submit")

    assert declined == ProgramRequest(
        kind="submit",
        part=None,
        reason="",
        program=None,
        references=(),
        submit=False,
    )
    halted = decode({"stop": "证据不足，不提交"}, "submit")

    assert halted == ProgramRequest(
        kind="stop",
        part=None,
        reason="证据不足，不提交",
        program=None,
        references=(),
        submit=False,
    )
    _refuses(
        {"program": _EDIT, "edit": _BASIS},
        "response",
        "program",
        "submit phase",
        phase="submit",
    )
    _refuses({"program": _QUERY}, "response", "program", "submit phase", phase="submit")
    _refuses({"target": "R@10"}, "response", "target", "submit phase", phase="submit")

    # act 阶段没有光秃秃的提交决定：既不停止也不跑程序的返回，什么都不推进。
    for offered in (True, False):
        _refuses({"submit": offered}, "response", "program")
    _refuses({}, "response", "submit", phase="submit")

    # 引用建议、停止理由各自保留；停止、程序和提交决定都可以带引用。
    cited = decode({"stop": "done", "references": ["E7"]}, "act")

    assert cited == ProgramRequest(
        kind="stop",
        part=None,
        reason="done",
        program=None,
        references=("E7",),
        submit=False,
    )
    asked = decode({"submit": True, "references": ["E7"]}, "submit")

    assert asked == ProgramRequest(
        kind="submit",
        part=None,
        reason="",
        program=None,
        references=("E7",),
        submit=True,
    )

    # 停止不带程序、依据或提交申请。
    _refuses({"stop": "done", "edit": _BASIS}, "response", "edit")
    for phase in _PHASES:
        _refuses({"stop": "done", "submit": True}, "response", "submit", phase=phase)

    # 验收不归模型：想在返回里写候选通过或被接受，只是未知字段，照样拒绝。
    for claimed in ("accepted", "passed", "verified"):
        verdict: Json = {"submit": True, claimed: True}
        _refuses(verdict, "response", claimed, phase="submit")

    # 阶段是 Runtime 给的，写错不是模型的错，直接报错。
    with pytest.raises(ValueError, match="phase"):
        decode({"submit": True}, "commit")  # type: ignore[arg-type]


def test_malformed_responses_are_refused() -> None:
    # 模型返回的东西不合形：说清是哪一处，什么都不带；不会抛出异常。
    number_as_source: Json = {**_BASIS, "parameters": {"B.delta": 4}}
    blank_name: Json = {**_BASIS, "parameters": {"": _SOURCE}}
    integer_key: Json = {**_BASIS, "parameters": {1: _SOURCE}}
    cases: tuple[tuple[object, Part], ...] = (
        ("edit B by 4", "response"),
        (None, "response"),
        (7, "response"),
        ([_EDIT], "response"),
        ({}, "response"),
        ({1: 2}, "response"),
        ({"edit": _BASIS}, "response"),
        ({"stop": "done", "program": _QUERY}, "response"),
        ({"stop": ""}, "stop"),
        ({"stop": 7}, "stop"),
        ({"stop": ["done"]}, "stop"),
        ({"program": _QUERY, "edit": "just move it"}, "edit basis"),
        ({"program": _QUERY, "edit": [1]}, "edit basis"),
        ({"program": _EDIT, "edit": {**_BASIS, "advice": "E7"}}, "edit basis"),
        ({"program": _EDIT, "edit": {**_BASIS, "passed": True}}, "edit basis"),
        ({"program": _EDIT, "edit": number_as_source}, "edit basis"),
        ({"program": _EDIT, "edit": blank_name}, "edit basis"),
        ({"program": _EDIT, "edit": integer_key}, "edit basis"),
        ({"program": _QUERY, "references": "E7"}, "references"),
        ({"program": _QUERY, "references": [7]}, "references"),
        ({"program": _QUERY, "references": [["E7"]]}, "references"),
        ({"program": _QUERY, "references": None}, "references"),
        ({"submmit": True}, "response"),
    )
    for response, part in cases:
        _refuses(response, part)

    # 多写的字段点名是哪一个；依据的字段写到了顶层，指明它该在哪里。
    _refuses({"submmit": True}, "response", "submmit")
    # 依据的字段写到了顶层：指明它该在哪里，并说明只有改图的程序才带依据——
    # 不改图的程序照着提示补一份依据，只会撞上第二面墙。
    _refuses(
        {"expected": "closer"},
        "response",
        "expected",
        "edit basis",
        "only a program that edits",
    )

    # 同在依据这一环，原因分得清：不是对象；来源不是文字、对象名为空或不是字符串；
    # 引用的建议写错了地方，无论写在依据里还是顶层，都指向 references。
    for badly in ("just move it", [1], 7):
        shaped: object = {"program": _EDIT, "edit": badly}
        _refuses(shaped, "edit basis", "object")
    mistyped: tuple[Json, ...] = (number_as_source, blank_name, integer_key)
    for stated in mistyped:
        shaped = {"program": _EDIT, "edit": stated}
        _refuses(shaped, "edit basis", "parameters")
    mislaid = {"program": _EDIT, "edit": {**_BASIS, "advice": "E7"}}
    _refuses(mislaid, "edit basis", "advice", "references")
    advised: Json = {"program": _EDIT, "edit": _BASIS, "advice": ["E7"]}
    _refuses(advised, "response", "advice", "references")


def _well_formed() -> dict[str, ProgramRequest]:
    """One request of each kind, built the way ``decode`` builds them."""
    return {
        "refused": ProgramRequest(
            kind="refused",
            part="program",
            reason="wrong",
            program=None,
            references=(),
            submit=False,
        ),
        "stop": ProgramRequest(
            kind="stop",
            part=None,
            reason="done",
            program=None,
            references=("E7",),
            submit=False,
        ),
        "submit": ProgramRequest(
            kind="submit",
            part=None,
            reason="",
            program=None,
            references=(),
            submit=True,
        ),
        "query": ProgramRequest(
            kind="query",
            part=None,
            reason="",
            program=Program(source=_QUERY),
            references=("E7",),
            submit=True,
        ),
        "edit": ProgramRequest(
            kind="edit",
            part=None,
            reason="",
            program=Program(source=_EDIT, basis=_BASIS_AFTER_DECODE),
            references=("E7",),
            submit=False,
        ),
    }


def _looked() -> Program:
    """A program that only reads."""
    return Program(source=_QUERY)


def _editing() -> Program:
    """A program that edits, with its basis."""
    return Program(source=_EDIT, basis=_BASIS_AFTER_DECODE)


# 记录自己守住形状。拒绝说明是哪一处、为什么，此外什么都不带；停止只带理由；
# 提交决定不带程序；只读请求必须有程序、程序不带依据；编辑请求的程序必须带依据。
# 引用随行，提交申请只跟程序或提交决定走。程序一栏给的是造程序的函数：到测试里
# 才造，记录构造出错时才报得出是哪一条。
_BROKEN_SHAPE: tuple[tuple[str, str, dict[str, object]], ...] = (
    ("refused", "without-a-part", {"part": None}),
    ("refused", "with-a-blank-part", {"part": " "}),
    ("refused", "without-a-reason", {"reason": ""}),
    ("refused", "carrying-a-program", {"program": _looked}),
    ("refused", "citing-advice", {"references": ("E7",)}),
    ("refused", "carrying-a-submit", {"submit": True}),
    ("stop", "with-a-blank-reason", {"reason": " "}),
    ("stop", "carrying-a-program", {"program": _looked}),
    ("stop", "carrying-a-submit", {"submit": True}),
    ("stop", "with-a-part", {"part": "program"}),
    ("submit", "with-a-reason", {"reason": "why"}),
    ("submit", "carrying-a-program", {"program": _looked}),
    ("submit", "with-a-part", {"part": "program"}),
    ("query", "without-a-program", {"program": None}),
    ("query", "editing", {"program": _editing}),
    ("query", "with-a-reason", {"reason": "why"}),
    ("query", "with-a-part", {"part": "program"}),
    ("edit", "not-editing", {"program": _looked}),
    ("edit", "without-a-program", {"program": None}),
    ("edit", "with-a-reason", {"reason": "why"}),
    ("edit", "with-a-part", {"part": "program"}),
)


@pytest.mark.parametrize(
    "kind, broken",
    [(kind, broken) for kind, _, broken in _BROKEN_SHAPE],
    ids=[f"{kind}-{what}" for kind, what, _ in _BROKEN_SHAPE],
)
def test_request_refuses_what_it_cannot_hold(kind: str, broken: dict[str, object]) -> None:
    changes = {
        name: value() if callable(value) else value for name, value in broken.items()
    }
    with pytest.raises(ValueError, match=f"{kind} request"):
        _rebuilt(_well_formed()[kind], **changes)


def test_a_request_of_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        _rebuilt(_well_formed()["submit"], kind="banana")


def test_references_are_kept_as_a_tuple() -> None:
    # 引用给的是名单时留成元组：冻结的记录里不留可变的名单。
    listed = _rebuilt(_well_formed()["stop"], references=["E7"])
    assert listed.references == ("E7",)
    assert isinstance(listed.references, tuple)


@pytest.mark.parametrize(
    "kind, wrong",
    (
        pytest.param("stop", ("",), id="blank-name"),
        pytest.param("query", (" ",), id="whitespace-name"),
        pytest.param("submit", (7,), id="not-text"),
        pytest.param("edit", "E7", id="not-a-list"),
    ),
)
def test_references_are_names(kind: str, wrong: object) -> None:
    # 引用的名字有名无实，记录也不收：空名、非文字、不是名单。
    with pytest.raises(ValueError, match="references"):
        _rebuilt(_well_formed()[kind], references=wrong)


@pytest.mark.parametrize(
    "source, stated, part, mentioned",
    (
        pytest.param("edit(id='B')\n", None, "edit basis", "basis", id="edit-needs-basis"),
        pytest.param("undo()\n", None, "edit basis", "basis", id="undo-needs-basis"),
        pytest.param(_SKILL, None, "edit basis", "basis", id="skill-needs-basis"),
        pytest.param(
            "submit()\n", _BASIS_AFTER_DECODE, "program", "not a tool", id="submit-called"
        ),
        pytest.param(
            _QUERY, _BASIS_AFTER_DECODE, "edit basis", "no edit", id="no-edit-call"
        ),
        pytest.param("   \n", None, "program", "nonblank", id="blank-source"),
        pytest.param("def (:\n", None, "program", "Python", id="unreadable-source"),
        pytest.param(_EDIT, _BARE, "edit basis", "recheck", id="bare-basis-for-edit"),
        pytest.param(_SKILL, _BARE, "edit basis", "recheck", id="bare-basis-for-skill"),
    ),
)
def test_program_refuses_what_it_cannot_hold(
    source: str, stated: EditBasis | None, part: Part, mentioned: str
) -> None:
    # 程序记录自己守住：改图的调用必须带依据；依据不能给不改图的程序；submit 不能
    # 调用；改对象的调用，依据里不能没有对象、参数来源和复查项。
    with pytest.raises(Refused, match=mentioned) as refusal:
        Program(source=source, basis=stated)
    assert refusal.value.part == part


@pytest.mark.parametrize(
    "part, blank",
    (
        pytest.param("target", "", id="blank-target"),
        pytest.param("checkpoint", " ", id="blank-checkpoint"),
        pytest.param("expected", "", id="blank-expected"),
        pytest.param("parameters", {"": "rule"}, id="nameless-object"),
        pytest.param("parameters", {"B.delta": 4}, id="numeric-source"),
        pytest.param("parameters", "B.delta: rule", id="parameters-not-an-object"),
        pytest.param("recheck", ("",), id="blank-recheck-name"),
        pytest.param("recheck", "spacing", id="recheck-not-a-list"),
    ),
)
def test_basis_refuses_what_it_cannot_hold(part: str, blank: object) -> None:
    # 依据的五项有名无实，直接构造也不成立。
    with pytest.raises(Refused, match=part):
        _basis_with(part, blank)


def test_a_program_the_parser_cannot_afford_to_read_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 解析时内存告急：和读不了的语法一样，回一个拒绝的请求，不往外抛（R08 已这么接）。
    program = "x = 1\n"
    real = ast.parse

    def starving(source: str, *args: object, **options: object) -> ast.AST:
        if source == program:
            raise MemoryError("no room for the syntax tree")
        return cast(ast.AST, cast(Any, real)(source, *args, **options))

    monkeypatch.setattr("rsi_eda.actor.request.ast.parse", starving)
    try:
        asked = decode({"program": program}, "act")
    except MemoryError as wrong:
        pytest.fail(f"decode let the parser's error out: {wrong!r}")

    assert asked.kind == "refused" and asked.program is None, asked
    said = "the program is not Python the Runtime can read"
    assert (asked.reason, asked.submit) == (said, False), asked
