"""R11: run one loop of diagnosis from no experience at all."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from itertools import count
from hashlib import sha256
from typing import Any, cast

import pytest

from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import (
    Answer,
    ApiBudget,
    RecordedDecision,
    Request,
    Session,
    ask,
)
from rsi_eda.core.geometry import Rect
from rsi_eda.repair.diagnose import Opening, RepairBudget, diagnose
from rsi_eda.repair.initial import (
    Assignment,
    InitialState,
    MarkerView,
    TaskTarget,
    classify_task,
)
from rsi_eda.runtime.budget import Charge, Ledger, Resource
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.tools.expand import CONDITIONS, Candidate, Condition
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import Limits, Parent, draft_identity
from rsi_eda.tools.rules import RuleBundle, RuleEntry

_PARENT = "p" * 64
_RULES = RuleBundle(
    "b" * 64, "v1", {"S.1": RuleEntry("shapes left of B keep 30 from it", "DBU")}
)
_MINIMUM = 30
_TARGET = "S.1@B@117"
_TO_LEFT = "measure(kind='spacing', interval=[0, 18], targets=[['A', 'C'], ['B']])"


def _shape(
    object_id: str,
    x0: int,
    x1: int,
    *,
    y0: int = 0,
    y1: int = 18,
    datatype: int = 3,
    editable: bool = False,
) -> ObjectView:
    return ObjectView(
        object_id=object_id,
        layer=71,
        datatype=datatype,
        bounds=Rect(x0, y0, x1, y1),
        editable=editable,
    )


def _layout(
    b_left: int = 117, a_left: int = 0, *, r_left: int = 215, tight: bool = False
) -> dict[str, ObjectView]:
    """§7.2 的三矩形、右侧邻居 R，以及 B 下面的通孔 V。A、B、C 获准编辑。"""
    return {
        "A": _shape("A", a_left, a_left + 90, editable=True),
        "C": _shape("C", 30, 88, editable=True),
        "B": _shape("B", b_left, b_left + 90, editable=True),
        "R": _shape("R", r_left, r_left + 85, editable=tight),
        "V": _shape("V", 150, 160, y0=4, y1=14, datatype=5),
    }


@dataclass(frozen=True)
class _Position:
    """One violation as the controlled backend reports it."""

    rule: str
    key: str
    bounds: Rect
    multiplicity: int = 1
    layer: int | None = 71
    datatype: int | None = 3


@dataclass(frozen=True)
class _Report:
    """A formal report of the controlled backend."""

    verification_id: str
    report_sha256: str
    status: str
    reason: str
    markers: tuple[MarkerView, ...]


class Layout:
    """A controlled backend: one rule, a spacing the shapes left of B must keep from B."""

    def __init__(
        self,
        *,
        settled: frozenset[Condition] = frozenset(CONDITIONS),
        extra: tuple[_Position, ...] = (),
        broken: BaseException | None = None,
        tight: bool = False,
        bounds: Rect | None = None,
        digest: str = _PARENT,
        unverified: bool = False,
        lying: str = "",
        standing: tuple[_Position, ...] = (),
        hook: Callable[[], None] | None = None,
        one_rule: bool = False,
    ) -> None:
        self.objects = _layout(tight=tight)
        self.hook = hook
        self.one_rule = one_rule
        self.first = self.objects
        self.lying = lying
        self.standing = standing
        self.settled = settled
        self.extra = extra
        self.broken = broken
        self.tight = tight
        self.bounds = bounds
        self.digest = digest
        self.unverified = unverified
        self.checked: list[Candidate] = []
        self.read: list[Candidate] = []

    def _positions(self, objects: Mapping[str, ObjectView]) -> tuple[_Position, ...]:
        """Two rules: S.1 the shapes left of B keep 30 from it; S.2 R keeps 10 from B."""
        left = max(objects["A"].bounds.x1, objects["C"].bounds.x1)
        right = objects["B"].bounds.x0
        found: list[_Position] = []
        if right - left < _MINIMUM:
            found.append(_Position("S.1", f"B@{right}", Rect(left, 0, right, 18)))
        near = objects["R"].bounds.x0
        if self.tight and near - objects["B"].bounds.x1 < 10:
            edge = objects["B"].bounds.x1
            rule = "S.1" if self.one_rule else "S.2"
            found.append(_Position(rule, f"R@{near}", Rect(edge, 0, near, 18)))
        return (*found, *self.standing)

    def _report(self, objects: Mapping[str, ObjectView]) -> _Report:
        return self._tell(self._positions(objects))

    def _tell(self, positions: tuple[_Position, ...]) -> _Report:
        said = ";".join(f"{item.rule}@{item.key}" for item in positions)
        digest = sha256(said.encode()).hexdigest()
        status = "UNVERIFIED" if self.unverified else "VERIFIED"
        return _Report(f"v-{digest[:12]}", digest, status, "", positions)

    def opening(self) -> Opening:
        return Opening(
            parent=Parent(self.digest, self.objects),
            report=self._report(self.objects),
            rules=_RULES,
            bounds=self.bounds,
        )

    def settles(self, candidate: Candidate) -> frozenset[Condition]:
        if self.hook is not None:
            self.hook()
        return self.settled

    def check(self, candidate: Candidate) -> Verification:
        self.checked.append(candidate)
        if self.broken is not None:
            raise self.broken
        positions = self._positions(candidate.draft.objects) + self.extra
        return Verification(
            status="VERIFIED",
            reason="",
            parent_digest=candidate.parent.digest,
            revision=candidate.draft.revision,
            candidate_facts=tuple(
                MarkerFact(item.rule, item.key, item.multiplicity) for item in positions
            ),
            parent_facts=tuple(
                MarkerFact(item.rule, item.key, item.multiplicity)
                for item in self._positions(self.objects)
            ),
            hard_status="PASSED",
            hard_items=(),
        )

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        self.read.append(candidate)
        self.objects = dict(candidate.draft.objects)
        digest = draft_identity(candidate.draft)
        report = self._report(self.objects)
        if self.lying == "all":
            report = self._report(self.first)
        elif self.lying == "half":
            # One violation of the first report is said to have survived.
            first = self._positions(self.first)
            now = self._positions(self.objects)
            report = self._tell(first[:1] + now[len(first):])
        return Opening(parent=Parent(digest, self.objects), report=report, rules=_RULES)


@dataclass(frozen=True)
class _Original:
    sha256: str


def _state(
    backend: Layout, *rules: str, strategy: str = "target_strict"
) -> InitialState:
    """The task as R01 classifies it on the backend's own report."""
    opening = backend.opening()
    return classify_task(
        _Original(backend.digest),
        opening.report,
        Assignment(
            experience="empty",
            strategy=cast(Any, strategy),
            targets=tuple(
                TaskTarget(f"R{number}", rule) for number, rule in enumerate(rules)
            ),
        ),
    )


class _Scripted:
    """A service that answers from a list."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        raw = self.answers.pop(0)

        def waiting() -> Answer:
            return Answer(raw=raw)

        return waiting


class Recorded:
    """The Actor as a recording: each answer goes through R10, in the same ledger."""

    def __init__(self, *answers: str) -> None:
        self.session = Session(_Scripted(*answers), "frozen-model@v1")
        self.shown: list[str] = []

    def __call__(
        self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act"
    ) -> RecordedDecision:
        self.shown.append(visible_input)
        return ask(self.session, visible_input, budget, phase=phase)


_QUOTAS: dict[Resource, int] = {
    "api": 12,
    "program": 12,
    "preview": 24,
    "measure": 24,
    "drc": 4,
}


def _budget(
    quotas: Mapping[Resource, int] | None = None, edits: bool = True, **changes: object
) -> RepairBudget:
    """A repair budget that may edit, booked in a fresh task ledger."""
    ledger = Ledger("task", _QUOTAS if quotas is None else quotas)
    charge = Charge(
        resource="api",
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id="task-1",
        purpose="repair",
    )
    options: dict[str, object] = dict(
        ledger=ledger,
        charge=charge,
        program=ProgramLimits(
            source_bytes=8192,
            nodes=2000,
            steps=2000,
            depth=16,
            calls=32,
            values=400_000,
            seconds=60.0,
        ),
        view=Limits(relations=256, objects=12),
        edits=edits,
    )
    options.update(changes)
    return RepairBudget(**cast(Any, options))


def _basis(
    name: str, checkpoint: str, expected: str, target: str = _TARGET
) -> dict[str, object]:
    return {
        "target": target,
        "checkpoint": checkpoint,
        "parameters": {f"{name}.delta": "rule S.1: 30"},
        "expected": expected,
        "recheck": ["spacing to R at B's right edge"],
    }


_DIALOGUE = (
    json.dumps({"program": f"gap = {_TO_LEFT}\n"}),
    json.dumps(
        {
            "program": "edit(id='A', side='left', delta=4)\nverify()\n",
            "edit": _basis("A", "spacing to B is 27", "spacing to B becomes 31"),
            "submit": True,
        }
    ),
    json.dumps(
        {
            "program": (
                f"left = {_TO_LEFT}\n"
                "undo()\n"
                f"near = inspect(ref='{_TARGET}')\n"
                "right = measure(kind='spacing', interval=[0, 18], "
                "targets=[['B'], ['R']])\n"
                "cover = measure(kind='coverage', interval=[0, 18], "
                "targets=[['V'], ['B']])\n"
            ),
            "edit": _basis(
                "B", "spacing to B is 29, not 31", "the draft is the parent again"
            ),
        }
    ),
    json.dumps(
        {
            "program": "edit(id='B', side='right', delta=4)\nverify()\n",
            "edit": _basis("B", "spacing to B is 27; to R is 8", "spacing to B becomes 31"),
            "submit": True,
        }
    ),
)


def _measured(program: Any) -> list[Any]:
    return [
        cast(dict[str, Any], exchange.reply.value)["value"]
        for exchange in program.exchanges
        if exchange.tool == "measure"
    ]


def test_retry_on_evidence() -> None:
    backend = Layout()
    actor = Recorded(*_DIALOGUE)
    budget = _budget()

    trace = diagnose(_state(backend, "S.1"), actor, backend, budget)

    assert (trace.outcome, trace.accepted, trace.formal_checks) == ("COMPLETED", 1, 2)
    assert [round.accepted for round in trace.rounds] == [False, False, False, True]

    # 第一稿：A 退了 4，C 接过有效边，正式检查在同一位置照旧报违规——不接受，父图不动。
    first_try = trace.rounds[1]
    assert first_try.verdict is not None
    verdict = (first_try.verdict.decision, first_try.verdict.reason)
    assert verdict == ("REJECTED", "target_retained")
    assert first_try.program is not None and first_try.program.outcome == "COMPLETED"

    # 失败后核对：间距是 29 不是 31（有效边换成了 C 的右边）；撤销、查右邻与通孔覆盖。
    checked = trace.rounds[2].program
    assert checked is not None and checked.outcome == "COMPLETED"
    assert _measured(checked) == [29, 8, 4]
    assert "target_retained" in trace.rounds[2].shown
    assert len(backend.read) == 1

    # 试过的两稿（A 退 4、B 右移 4）都留在轨迹里，各一次。
    assert [draft.revision for draft in trace.attempts] == ["1", "2"], trace

    # 换侧送验：B 右移 4，接受，父图推进；按新报告重新定位，目标已不在。
    assert backend.read == [trace.rounds[3].candidate]
    kept = cast(Candidate, trace.rounds[3].candidate)
    assert trace.parent.digest == draft_identity(kept.draft)
    assert trace.parent.objects["B"].bounds == Rect(121, 0, 211, 18)
    assert (trace.report.markers, trace.left) == ((), ())
    assert budget.ledger.balance("drc").charged == 2
    assert len(actor.shown) == 4


def test_exhausted() -> None:
    measuring = json.dumps({"program": f"gap = {_TO_LEFT}\n"})

    # 无新证据：同一个程序在同一份草稿上再跑一次，学不到新东西——停下，父图原样。
    backend = Layout()
    budget = _budget()
    actor = Recorded(measuring, measuring, measuring)
    trace = diagnose(_state(backend, "S.1"), actor, backend, budget)
    assert (trace.outcome, trace.reason) == (
        "UNREPAIRED",
        "no new evidence: this program already ran on this draft",
    ), trace
    assert [turn.number for turn in trace.rounds] == [1, 2]
    assert (trace.parent.digest, trace.parent.objects) == (_PARENT, _layout())
    assert (trace.accepted, budget.ledger.balance("drc").charged) == (0, 0)

    # 无必要预算：轮到下一次提问、下一段程序或正式检查时付不起，停下并保留父图。
    backend = Layout()
    budget = _budget({**_QUOTAS, "api": 1})
    trace = diagnose(_state(backend, "S.1"), Recorded(*_DIALOGUE), backend, budget)
    assert trace.outcome == "UNREPAIRED", trace
    assert trace.reason.startswith("the model did not answer:"), trace.reason
    assert [turn.number for turn in trace.rounds] == [1, 2]
    assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()

    # 一次正式检查都付不起，或一段程序都跑不了：提问之前就停，不为白问付钱。
    short: list[tuple[dict[Resource, int], str]] = [
        ({"drc": 0}, "no budget for the formal check: none left"),
        ({"program": 0}, "no budget for a program: none left"),
    ]
    for quotas, why in short:
        backend = Layout()
        budget = _budget({**_QUOTAS, **quotas})
        trace = diagnose(_state(backend, "S.1"), Recorded(*_DIALOGUE), backend, budget)
        assert (trace.outcome, trace.reason, trace.rounds) == ("UNREPAIRED", why, ()), trace
        assert budget.ledger.events == ()
        assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()

    # 检查得起一次：那一稿被拒之后不再提问，父图还是原图。
    backend = Layout()
    budget = _budget({**_QUOTAS, "drc": 1})
    trace = diagnose(_state(backend, "S.1"), Recorded(*_DIALOGUE[:2]), backend, budget)
    assert (trace.outcome, trace.formal_checks) == ("UNREPAIRED", 1), trace
    stopped = "no budget for the formal check: none left"
    numbers = [turn.number for turn in trace.rounds]
    assert (trace.reason, numbers) == (stopped, [1, 2]), trace
    assert len(backend.checked) == 1
    assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()

    # 局部可行，全图新增位置：预演说可以送验，正式检查在别处多出一个位置——不接受。
    stray = _Position("S.9", "X@500", Rect(500, 0, 520, 18))
    backend = Layout(extra=(stray,))
    budget = _budget()
    stopping = json.dumps({"stop": "no further idea"})
    trace = diagnose(
        _state(backend, "S.1"), Recorded(_DIALOGUE[3], stopping), backend, budget
    )
    tried = trace.rounds[0]
    assert tried.expansion is not None and tried.verdict is not None
    assert tried.expansion.outcome == "READY_TO_VERIFY"
    verdict = (tried.verdict.decision, tried.verdict.reason, tried.verdict.added)
    assert verdict == ("REJECTED", "new_location", 1), trace
    assert (tried.accepted, trace.accepted, backend.read) == (False, 0, [])
    assert trace.outcome == "UNREPAIRED"
    assert trace.reason == "the Actor stopped: no further idea"
    assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()
    check = json.loads(trace.rounds[1].shown)["last"]["check"]
    assert (check["added"], check["residual"]) == (1, [["S.9", "X@500", 1]])
    assert budget.ledger.balance("drc").charged == 1


def _stop(reason: str) -> str:
    return json.dumps({"stop": reason})


def _move(name: str, delta: int, *, target: str = _TARGET, apply: bool = True) -> str:
    """A recorded answer that moves one shape right and asks for verification."""
    answer: dict[str, object] = {
        "program": f"edit(id='{name}', side='right', delta={delta})\nverify()\n",
        "edit": _basis(
            name,
            f"{name} is where the report puts it",
            f"{name} moves {delta}",
            target,
        ),
    }
    if apply:
        answer["submit"] = True
    return json.dumps(answer)


def _first(trace: Any) -> Any:
    return trace.rounds[0]


def test_nothing_learned_stops_the_loop() -> None:
    backend = Layout()
    budget = _budget()
    silent = json.dumps({"program": "x = 1\n"})

    # 一次工具都不调的程序什么也没说。
    trace = diagnose(_state(backend, "S.1"), Recorded(silent), backend, budget)
    assert (trace.outcome, trace.reason) == (
        "UNREPAIRED",
        "no new evidence: the program called no tool",
    ), trace
    assert [turn.number for turn in trace.rounds] == [1]

    # 同一句被拒的回答来两次：没有新东西。
    stray = json.dumps({"program": "verify()\n", "extra": 1})
    backend = Layout()
    budget = _budget()
    trace = diagnose(_state(backend, "S.1"), Recorded(stray, stray), backend, budget)
    assert trace.reason == "no new evidence: the same refused answer came twice", trace
    assert [turn.program for turn in trace.rounds] == [None, None]
    assert "unknown fields" in trace.rounds[1].shown
    assert budget.ledger.balance("program").charged == 0

    # 换了一句还是被拒，各有各的原因：都给模型看；改对了口，循环接着走。
    backend = Layout()
    budget = _budget()
    other = json.dumps({"program": "verify()\n", "submit": "yes"})
    looking = json.dumps({"program": f"gap = {_TO_LEFT}\n"})
    actor = Recorded(stray, other, looking, _stop("enough"))
    trace = diagnose(_state(backend, "S.1"), actor, backend, budget)
    assert (trace.outcome, trace.reason) == ("UNREPAIRED", "the Actor stopped: enough")
    ran = [turn.program is not None for turn in trace.rounds]
    assert ran == [False, False, True, False], trace
    assert "submit must be a boolean" in trace.rounds[2].shown


def test_an_eliminated_candidate_is_never_checked() -> None:
    backend = Layout(bounds=Rect(-100, 0, 210, 18))
    budget = _budget()

    trace = diagnose(
        _state(backend, "S.1"), Recorded(_move("B", 4), _stop("blocked")), backend, budget
    )

    tried = _first(trace)
    assert tried.expansion is not None
    assert tried.expansion.outcome == "LOCAL_BLOCKER"
    assert [blocker.kind for blocker in tried.expansion.blockers] == ["out_of_bounds"]
    assert (tried.verdict, backend.checked, backend.read) == (None, [], [])
    assert budget.ledger.balance("drc").charged == 0
    assert (trace.outcome, trace.accepted) == ("UNREPAIRED", 0)
    assert trace.parent.objects == _layout()
    assert "LOCAL_BLOCKER" in trace.rounds[1].shown
    assert '"out_of_bounds"' in trace.rounds[1].shown

    # 被淘汰的稿放下之后，工作区还能接着改：撤销之后把 A 和 C 一起往左挪，就被接受。
    gentler = json.dumps(
        {
            "program": (
                "undo()\n"
                "edit(id='A', side='left', delta=4)\n"
                "edit(id='C', side='left', delta=4)\n"
                "verify()\n"
            ),
            "edit": {
                **_basis("A", "c", "e"),
                "parameters": {"A.delta": "rule S.1: 30", "C.delta": "rule S.1: 30"},
            },
            "submit": True,
        }
    )
    backend = Layout(bounds=Rect(-100, 0, 210, 18))
    trace = diagnose(
        _state(backend, "S.1"), Recorded(_move("B", 4), gentler), backend, _budget()
    )
    done = (trace.outcome, trace.accepted, trace.formal_checks)
    assert done == ("COMPLETED", 1, 1), trace
    assert (trace.parent.objects["A"].bounds, trace.parent.objects["C"].bounds) == (
        Rect(-4, 0, 86, 18),
        Rect(26, 0, 84, 18),
    )


def test_a_candidate_short_of_evidence_is_not_sent() -> None:
    # 缺连通证据：局部再干净也不送验（§8.3「DRC 清零但连通缺证也不能提交」的前半段）。
    backend = Layout(settled=frozenset({"authorization", "protection", "integrity"}))
    budget = _budget()

    trace = diagnose(
        _state(backend, "S.1"), Recorded(_move("B", 4), _stop("no proof")), backend, budget
    )

    looked = _first(trace).expansion
    assert looked is not None
    assert (looked.outcome, looked.unsettled, looked.reason) == (
        "INSUFFICIENT",
        ("connectivity",),
        "observation incomplete",
    ), trace
    spent = budget.ledger.balance("drc").charged
    assert (_first(trace).verdict, backend.checked, spent) == (None, [], 0)
    assert "observation incomplete" in trace.rounds[1].shown
    assert "connectivity" in trace.rounds[1].shown
    assert backend.read == []


def test_a_gap_the_looking_cannot_close_is_left_to_the_formal_check() -> None:
    # 一下挪到空处：向右补查一轮，缺口还在、又没有新东西，补查到此为止
    # （A12「扩窗无进展」）；余下的缺口只有完整检查能覆盖，账本里有一次，就交给它（R06）。
    backend = Layout()
    budget = _budget()

    trace = diagnose(
        _state(backend, "S.1"), Recorded(_move("B", 500)), backend, budget
    )

    looked = _first(trace).expansion
    assert looked is not None
    assert (looked.exit_reason, looked.gaps, looked.formal_checks) == (
        "no_progress",
        ("reaches_window_right",),
        1,
    ), trace
    assert [(one.reach_dbu, one.gap) for one in looked.rounds] == [
        (200, "reaches_window_right")
    ]
    # 验证里的预演一次，补查一轮：都是显式预演，补查记在轮到它的那一轮名下。
    assert budget.ledger.balance("preview").charged == 2
    booked = {one.request.event_id for one in budget.ledger.events}
    assert len([one for one in booked if one.startswith("task-1:1:")]) == 1
    assert (trace.outcome, trace.formal_checks) == ("COMPLETED", 1)
    assert trace.parent.objects["B"].bounds == Rect(617, 0, 707, 18)

    # 范围预算不够一步：一步也不看，补查记下是预算停的，余下的缺口同样交给正式检查。
    for reach in (0, 100):
        backend = Layout()
        budget = _budget(reach_dbu=reach)
        trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 500)), backend, budget)
        looked = _first(trace).expansion
        assert looked is not None and looked.exit_reason == "budget", (reach, trace)
        assert (trace.outcome, trace.formal_checks) == ("COMPLETED", 1), trace
        assert budget.ledger.balance("preview").charged == 1

    # 模型不申请提交：补查的结论与缺口的去向都给它看。
    backend = Layout()
    declining = json.dumps({"submit": False})
    actor = Recorded(_move("B", 500, apply=False), declining, _stop("leave"))
    trace = diagnose(_state(backend, "S.1"), actor, backend, _budget())
    last = json.loads(trace.rounds[1].shown)["last"]
    assert last["expansion"] == {
        "outcome": "READY_TO_VERIFY",
        "reason": "",
        "exit_reason": "no_progress",
        "gaps": ["reaches_window_right"],
        "unsettled": [],
        "blockers": [],
    }, trace


def test_the_submit_is_asked_for_when_no_application_came() -> None:
    asking = _move("B", 4, apply=False)

    backend = Layout()
    trace = diagnose(
        _state(backend, "S.1"),
        Recorded(asking, json.dumps({"submit": True})),
        backend,
        _budget(),
    )
    assert (trace.outcome, trace.accepted) == ("COMPLETED", 1), trace
    asked = _first(trace).submit
    assert asked is not None and asked.request.phase == "submit"
    assert asked.decision is not None and asked.decision.kind == "submit"
    assert '"decision": "ADVANCE"' in asked.request.messages[-1].content

    # 模型不申请：候选放下，父图不动，循环接着走。
    backend = Layout()
    budget = _budget()
    trace = diagnose(
        _state(backend, "S.1"),
        Recorded(asking, json.dumps({"submit": False}), _stop("leave it")),
        backend,
        budget,
    )
    assert (trace.outcome, trace.accepted, backend.read) == ("UNREPAIRED", 0, []), trace
    tried = _first(trace)
    assert tried.verdict is not None and tried.verdict.decision == "ADVANCE"
    assert tried.accepted is False
    assert trace.parent.objects == _layout()
    told = json.loads(trace.rounds[1].shown)["last"]
    assert told["submit"] == {"outcome": "ANSWERED", "kind": "submit"}
    assert told["accepted"] is False
    asked = [one.request.event_id for one in budget.ledger.events]
    asked = sorted({one for one in asked if one.endswith(".submit")})
    assert asked == ["task-1:1.submit"]

    # 在 submit 阶段直接停：同样放下。
    backend = Layout()
    trace = diagnose(
        _state(backend, "S.1"), Recorded(asking, _stop("not sure")), backend, _budget()
    )
    assert (trace.outcome, trace.reason, backend.read) == (
        "UNREPAIRED",
        "the Actor stopped: not sure",
        [],
    ), trace


def test_targets_are_located_again_after_an_acceptance() -> None:
    # 严格目标：一次送验要清掉全部目标；接受之后按新报告重新定位，一个不剩才算完。
    backend = Layout(tight=True)
    both = json.dumps(
        {
            "program": (
                "edit(id='B', side='right', delta=4)\n"
                "edit(id='R', side='right', delta=10)\n"
                "verify()\n"
            ),
            "edit": {
                **_basis(
                    "B", "S.1 at B@117 and S.2 at R@215", "both are gone", "S.1@B@117"
                ),
                "parameters": {"B.delta": "rule S.1: 30", "R.delta": "rule S.2: 10"},
            },
            "submit": True,
        }
    )
    trace = diagnose(_state(backend, "S.1", "S.2"), Recorded(both), backend, _budget())
    assert (trace.outcome, trace.accepted, len(trace.rounds)) == ("COMPLETED", 1, 1), trace
    assert '"targets": ["S.1@B@117", "S.2@R@215"]' in _first(trace).shown
    assert (trace.left, trace.report.markers) == ((), ())
    assert (trace.parent.objects["B"].bounds, trace.parent.objects["R"].bounds) == (
        Rect(121, 0, 211, 18),
        Rect(225, 0, 310, 18),
    )

    # 读回的报告里目标还在：接受过也不算完，按那份报告重新定位，接着走。
    backend = Layout(lying="all")
    trace = diagnose(
        _state(backend, "S.1"),
        Recorded(_move("B", 4), _stop("still there")),
        backend,
        _budget(),
    )
    assert (trace.outcome, trace.accepted, len(trace.rounds)) == ("PARTIAL", 1, 2), trace
    assert [turn.accepted for turn in trace.rounds] == [True, False]
    assert [turn.read is not None for turn in trace.rounds] == [True, False]
    assert '"targets": ["S.1@B@117"]' in trace.rounds[1].shown
    check = json.loads(trace.rounds[1].shown)["last"]["check"]
    assert (check["removed"], check["added"], check["retained"]) == (1, 0, 0)
    newer = cast(Candidate, trace.rounds[0].candidate)
    assert newer.parent.digest == _PARENT and trace.parent.digest != _PARENT
    assert [spot.key for spot in trace.left[0].locations] == ["B@117"]


def test_block_progress_counts_what_is_left() -> None:
    backend = Layout(tight=True)
    state = _state(backend, strategy="block_progress")
    first = _move("B", 4, target="S.1@B@117")
    second = _move("R", 10, target="S.2@R@215")

    done = diagnose(state, Recorded(first, second), backend, _budget())
    assert (done.outcome, done.accepted) == ("COMPLETED", 2), done
    # 两份父图上各试过一稿：都留在轨迹里。
    assert [draft.revision for draft in done.attempts] == ["1", "1"], done
    assert done.attempts[0].objects["R"].bounds == Rect(215, 0, 300, 18)
    assert done.attempts[1].objects["R"].bounds == Rect(225, 0, 310, 18)

    backend = Layout(tight=True)
    state = _state(backend, strategy="block_progress")
    part = diagnose(state, Recorded(first, _stop("the rest is fine")), backend, _budget())
    assert (part.outcome, part.reason, part.accepted) == (
        "PARTIAL",
        "the Actor stopped: the rest is fine",
        1,
    ), part
    # 整块模式没有预指派的目标：每轮给模型看的是新报告里剩下的违例。
    assert '"targets": ["S.1@B@117", "S.2@R@215"]' in _first(part).shown
    assert '"targets": ["S.2@R@215"]' in part.rounds[1].shown
    left = cast(tuple[_Position, ...], part.report.markers)
    assert [item.rule for item in left] == ["S.2"]
    assert len(part.rounds) == 2


def test_a_broken_formal_check_is_not_a_verdict() -> None:
    backend = Layout(broken=RuntimeError("klayout died"))
    budget = _budget()

    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)

    assert (trace.outcome, trace.reason) == (
        "UNVERIFIED",
        "the formal check came to nothing: it could not start: RuntimeError: klayout died",
    ), trace
    leaving = Layout(broken=SystemExit(3))
    trace = diagnose(_state(leaving, "S.1"), Recorded(_move("B", 4)), leaving, _budget())
    assert (trace.outcome, trace.reason) == (
        "UNVERIFIED",
        "the formal check came to nothing: it could not start: SystemExit: 3",
    ), trace
    assert _first(trace).verdict is None and trace.formal_checks == 0
    assert (trace.accepted, backend.read) == (0, [])
    assert trace.parent.objects == _layout()
    assert len(trace.left) == 1 and trace.left[0].rule == "S.1"
    spent = budget.ledger.balance("drc")
    assert (spent.charged, spent.started, spent.not_started) == (1, 0, 1)


def test_a_task_that_need_not_be_started_asks_nothing() -> None:
    clean = Layout()
    clean.objects = _layout(b_left=121)
    budget = _budget()
    trace = diagnose(_state(clean, "S.1"), Recorded(), clean, budget)
    assert (trace.outcome, trace.rounds, budget.ledger.events) == ("NO_REPAIR", (), ())
    assert trace.reason == "nothing to repair: layout clean", trace.reason

    unclear = Layout(standing=(_Position("S.1", "B@999", Rect(900, 0, 999, 18)),))
    trace = diagnose(_state(unclear, "S.1"), Recorded(), unclear, _budget())
    assert (trace.outcome, trace.rounds) == ("TARGET_UNCLEAR", ()), trace

    unverified = Layout(unverified=True)
    trace = diagnose(_state(unverified, "S.1"), Recorded(), unverified, _budget())
    assert (trace.outcome, trace.rounds) == ("UNVERIFIED", ()), trace


def test_a_layout_other_than_the_classified_one_is_refused() -> None:
    backend = Layout()
    state = _state(backend, "S.1")
    stranger = Layout(digest="q" * 64)
    budget = _budget()

    trace = diagnose(state, Recorded(_move("B", 4)), stranger, budget)

    assert (trace.outcome, trace.rounds, budget.ledger.events) == ("UNVERIFIED", (), ())
    strange = "the opened layout or its report is not the one that was classified"
    assert trace.reason == strange, trace
    assert trace.parent.digest == "q" * 64 and trace.left == ()

    # 图对得上、报告对不上：同样不作数。
    backend = Layout()
    state = _state(backend, "S.1")
    backend.standing = (_Position("S.9", "X@500", Rect(500, 0, 520, 18)),)
    trace = diagnose(state, Recorded(_move("B", 4)), backend, _budget())
    assert (trace.outcome, trace.rounds) == ("UNVERIFIED", ()), trace


def test_the_edits_gate_is_closed_until_a_run_opens_it() -> None:
    backend = Layout()

    trace = diagnose(
        _state(backend, "S.1"),
        Recorded(_move("B", 4), _stop("cannot edit")),
        backend,
        _budget(edits=False),
    )

    tried = _first(trace)
    assert tried.program is not None and tried.program.outcome == "REFUSED"
    assert "edits are not enabled" in tried.program.reason
    assert "edits are not enabled" in trace.rounds[1].shown
    refused = '"reply": {"outcome": "refused", "reason": "edits are not '
    refused += 'enabled'
    assert refused in trace.rounds[1].shown
    assert (trace.accepted, backend.checked, backend.read) == (0, [], [])
    template = _budget()
    bare = RepairBudget(
        ledger=template.ledger,
        charge=template.charge,
        program=template.program,
        view=template.view,
    )
    assert bare.edits is False


def test_large_target_lists_are_trimmed_in_the_visible_facts() -> None:
    standing = tuple(
        _Position("S.9", f"X@{i}", Rect(500 + i, 0, 520 + i, 18)) for i in range(20)
    )
    backend = Layout(standing=standing)
    trace = diagnose(
        _state(backend, strategy="block_progress"), Recorded(_stop("done")),
        backend, _budget(),
    )
    task = json.loads(trace.rounds[0].shown)["task"]
    assert task["strategy"] == "block_progress"
    assert len(task["targets"]) == 16
    assert task["targets_total"] == 21
    assert task["targets"][0] == "S.1@B@117"


def test_what_the_actor_is_shown() -> None:
    backend = Layout()
    actor = Recorded(*_DIALOGUE)

    trace = diagnose(_state(backend, "S.1"), actor, backend, _budget())

    first = json.loads(trace.rounds[0].shown)
    assert first["task"] == {"strategy": "target_strict", "targets": ["S.1@B@117"]}
    assert first["now"] == {"parent": _PARENT, "revision": None}
    assert "last" not in first
    second = json.loads(trace.rounds[1].shown)["last"]["program"]
    assert [call["tool"] for call in second["calls"]] == ["measure"]
    assert second["calls"][0]["keywords"] == {
        "kind": "spacing",
        "interval": [0, 18],
        "targets": [["A", "C"], ["B"]],
    }
    assert second["calls"][0]["reply"]["value"]["value"] == 27
    third = json.loads(trace.rounds[2].shown)
    check = third["last"]["check"]
    assert (check["decision"], check["reason"], check["by_rule"]) == (
        "REJECTED",
        "target_retained",
        {"S.1": [0, 0, 1]},
    )
    assert check["residual"] == [["S.1", "B@117", 1]]
    assert (check["removed"], check["added"], check["retained"]) == (0, 0, 1)
    assert third["last"]["expansion"]["outcome"] == "READY_TO_VERIFY"
    assert (third["now"]["revision"], third["last"]["accepted"]) == ("1", False)
    fourth = json.loads(trace.rounds[3].shown)
    tools = [call["tool"] for call in fourth["last"]["program"]["calls"]]
    assert tools == ["measure", "undo", "inspect", "measure", "measure"]
    assert fourth["now"]["revision"] is None
    json.dumps(trace.rounds[3].shown)

    # 按位置给的参数也原样给模型看。
    backend = Layout()
    reading = json.dumps({"program": "text = rule('S.1')\n"})
    trace = diagnose(
        _state(backend, "S.1"), Recorded(reading, _stop("enough")), backend, _budget()
    )
    call = json.loads(trace.rounds[1].shown)["last"]["program"]["calls"][0]
    assert (call["tool"], call["arguments"], call["keywords"]) == ("rule", ["S.1"], {})


def test_every_spend_is_booked_under_its_own_name() -> None:
    backend = Layout()
    actor = Recorded(*_DIALOGUE)
    budget = _budget()

    trace = diagnose(_state(backend, "S.1"), actor, backend, budget)

    events = budget.ledger.events
    asked = [event.request.event_id for event in events if event.request.resource == "api"]
    assert asked == [f"task-1:{number}.act" for number in range(1, 5) for _ in range(4)]
    ran = [
        event.request
        for event in events
        if event.request.resource == "program" and event.state == "reserved"
    ]
    assert [(one.event_id, one.purpose) for one in ran] == [
        ("task-1:1.program", "query"),
        ("task-1:2.program", "edit"),
        ("task-1:3.program", "edit"),
        ("task-1:4.program", "edit"),
    ]
    assert all(one.input_digest for one in ran)
    checked = [
        event.request
        for event in events
        if event.request.resource == "drc" and event.state == "reserved"
    ]
    candidates = [
        draft_identity(turn.candidate.draft)
        for turn in trace.rounds
        if turn.candidate is not None
    ]
    assert [one.event_id for one in checked] == ["task-1:2.drc", "task-1:4.drc"]
    assert [one.purpose for one in checked] == ["formal", "formal"]
    whose = ("run-1", "task-1", 1, 1)
    for one in (*ran, *checked):
        assert (one.run_id, one.task_id, one.revision, one.attempt_id) == whose
    assert [one.input_digest for one in checked] == candidates
    previews = [
        event.request.event_id
        for event in events
        if event.request.resource == "preview" and event.state == "reserved"
    ]
    assert previews == ["task-1:2#2", "task-1:4#2"]
    steps = {"reserved", "charged", "started", "completed"}
    assert {event.state for event in events} == steps
    bound = {
        (
            event.request.run_id,
            event.request.task_id,
            event.request.revision,
            event.request.attempt_id,
        )
        for event in events
    }
    assert bound == {("run-1", "task-1", 1, 1)}
    assert budget.ledger.balance("api").charged == len(actor.shown) == 4


_BEFORE = "the task ran out of time before it: time exhausted"
_DURING = "it ran out of the task's time: time exhausted"
_OUT_OF_TIME: list[tuple[float, str, str]] = [
    (4.5, "UNREPAIRED", "no budget for a program: time exhausted"),
    (5.5, "UNREPAIRED", f"the program did not finish: {_BEFORE}"),
    (6.5, "UNREPAIRED", f"the program did not finish: {_DURING}"),
    (12.5, "UNREPAIRED", "no budget for the formal check: time exhausted"),
    (13.5, "UNVERIFIED", f"the formal check came to nothing: {_BEFORE}"),
    (14.5, "UNVERIFIED", f"the formal check came to nothing: {_DURING}"),
]


@pytest.mark.parametrize(("seconds", "outcome", "reason"), _OUT_OF_TIME)
def test_the_task_clock_running_out_stops_at_the_step_it_ran_out(
    seconds: float, outcome: str, reason: str
) -> None:
    # 账本的钟每读一次走一秒：整题的时间在哪一步用完，就停在那一步，父图原样。
    backend = Layout()
    ticks = count(0.0, 1.0)
    ledger = Ledger("task", _QUOTAS, seconds=seconds, clock=lambda: next(ticks))
    budget = replace(_budget(), ledger=ledger)

    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)

    assert (trace.outcome, trace.reason) == (outcome, reason), trace
    assert [turn.number for turn in trace.rounds] == [1]
    assert (trace.accepted, backend.read) == (0, [])
    assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()


def test_a_backend_that_breaks_around_the_check_is_not_a_verdict() -> None:
    # 核不了条件、读不回已接受的稿：都不是对几何的裁决，父图不动。
    backend = Layout()
    broken: list[BaseException] = []

    def fail() -> None:
        raise broken[0]

    backend.hook = fail
    settling = "the backend's word on the candidate could not be taken"
    for wrong in (RuntimeError("no net list"), SystemExit(3)):
        broken[:] = [wrong]
        budget = _budget()
        trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)
        assert (trace.outcome, trace.reason) == (
            "UNVERIFIED",
            f"{settling}: {type(wrong).__name__}: {wrong}",
        ), trace
        assert (_first(trace).candidate, backend.checked, backend.read) == (None, [], [])
        assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()

    class Textless(Exception):
        """An exception whose text cannot even be asked for."""

        def __str__(self) -> str:
            raise SystemExit(9)

    broken[:] = [Textless()]
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())
    assert (trace.outcome, trace.reason) == (
        "UNVERIFIED",
        f"{settling}: Textless: ",
    ), trace

    class Unreadable(Layout):
        def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
            raise OSError("disk gone")

    backend = Unreadable()
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())
    assert (trace.outcome, trace.reason) == (
        "UNVERIFIED",
        "the accepted candidate could not be read back: OSError: disk gone",
    ), trace
    tried = _first(trace)
    assert tried.verdict is not None and tried.verdict.decision == "ADVANCE"
    assert tried.accepted is False and trace.accepted == 0
    assert trace.parent.digest == _PARENT and trace.parent.objects == _layout()
    assert trace.rounds[0].candidate is not None


def test_repair_budgets_refuse_what_they_cannot_use() -> None:
    template = _budget()
    for changes in (
        {"step_dbu": 0},
        {"step_dbu": -1},
        {"reach_dbu": -1},
        {"reach_dbu": 2.0},
    ):
        with pytest.raises(ValueError):
            replace(template, **cast(Any, changes))
    assert replace(template, reach_dbu=0).reach_dbu == 0


def test_only_declared_targets_are_named() -> None:
    # 报告里另有一条不是本题目标的旧违例：给模型看的目标里不列它。
    old = _Position("S.9", "X@500", Rect(500, 0, 520, 18))
    backend = Layout(standing=(old,))
    trace = diagnose(
        _state(backend, "S.1"), Recorded(_DIALOGUE[3], _stop("done")), backend, _budget()
    )
    assert (trace.outcome, trace.accepted) == ("COMPLETED", 1), trace
    assert '"targets": ["S.1@B@117"]' in _first(trace).shown
    assert "S.9" not in _first(trace).shown
    left = cast(tuple[_Position, ...], trace.report.markers)
    assert [item.rule for item in left] == ["S.9"]


def test_a_program_out_of_its_limits_is_reported_to_the_actor() -> None:
    # 程序跑过了自己的步数：已经调过的工具与停下的原因都给模型看。
    runaway = json.dumps(
        {
            "program": (
                "near = inspect()\n"
                "total = 0\n"
                "for i in range(1500):\n"
                "    total = total + i\n"
                "verify()\n"
            )
        }
    )
    backend = Layout()

    trace = diagnose(
        _state(backend, "S.1"), Recorded(runaway, _stop("too slow")), backend, _budget()
    )

    ran = _first(trace).program
    assert ran is not None and ran.outcome == "EXHAUSTED", trace
    told = json.loads(trace.rounds[1].shown)["last"]["program"]
    assert (told["outcome"], told["reason"]) == ("EXHAUSTED", ran.reason)
    assert "steps" in told["reason"]
    assert [call["tool"] for call in told["calls"]] == ["inspect"]
    assert (trace.accepted, backend.checked) == (0, [])


def test_the_same_program_is_new_only_when_something_changed() -> None:
    # 依据写错了被拒，改对之后同一个程序照跑：依据也是程序的一部分。
    misnamed = json.dumps(
        {
            "program": "edit(id='B', side='right', delta=4)\nverify()\n",
            "edit": {
                **_basis("A", "c", "e"),
                "parameters": {"A.delta": "rule S.1: 30"},
            },
            "submit": True,
        }
    )
    named = json.dumps(
        {
            "program": "edit(id='B', side='right', delta=4)\nverify()\n",
            "edit": {
                **_basis("A", "c", "e"),
                "parameters": {"B.delta": "rule S.1: 30"},
            },
            "submit": True,
        }
    )
    backend = Layout()
    trace = diagnose(
        _state(backend, "S.1"), Recorded(misnamed, named), backend, _budget()
    )
    assert (trace.outcome, trace.accepted) == ("COMPLETED", 1), trace
    refused = _first(trace).program
    assert refused is not None and refused.outcome == "REFUSED"

    # 草稿换了，同一个程序就值得再跑一次。
    looking = json.dumps({"program": "seen = preview()\n"})
    moving = json.dumps(
        {"program": "edit(id='B', side='right', delta=4)\n", "edit": _basis("B", "c", "e")}
    )
    answers = (moving, looking, moving, looking, _stop("enough"))
    backend = Layout()
    trace = diagnose(_state(backend, "S.1"), Recorded(*answers), backend, _budget())
    assert [turn.number for turn in trace.rounds] == [1, 2, 3, 4, 5], trace
    assert trace.reason == "the Actor stopped: enough"
    revisions = [json.loads(turn.shown)["now"]["revision"] for turn in trace.rounds]
    assert revisions == [None, "1", "1", "2", "2"], trace

    # 草稿没换：不同的程序各跑各的，同一个程序再跑一次学不到新东西。
    reading = json.dumps({"program": "text = rule(rule_id='S.1')\n"})
    backend = Layout()
    reader = Recorded(looking, reading, _stop("enough"))
    trace = diagnose(_state(backend, "S.1"), reader, backend, _budget())
    assert (trace.outcome, trace.reason) == ("UNREPAIRED", "the Actor stopped: enough")
    assert [turn.program is not None for turn in trace.rounds] == [True, True, False]
    backend = Layout()
    trace = diagnose(_state(backend, "S.1"), Recorded(looking, looking), backend, _budget())
    assert trace.reason == "no new evidence: this program already ran on this draft"


def test_the_view_is_the_one_the_budget_gives() -> None:
    backend = Layout()
    narrow = replace(_budget(), view=Limits(relations=256, objects=2))
    looking = json.dumps({"program": "near = inspect(ref='S.1@B@117')\n"})

    trace = diagnose(
        _state(backend, "S.1"), Recorded(looking, _stop("enough")), backend, narrow
    )

    told = json.loads(trace.rounds[1].shown)["last"]["program"]["calls"][0]["reply"]
    page = told["value"]
    assert (len(page["items"]), page["total"], page["truncated"]) == (2, 5, True), page


def test_a_target_stays_while_any_of_its_places_shows() -> None:
    # 一处目标占两个位置；读回的报告说其中一个还在：目标没修完，重新定位后接着走。
    backend = Layout(tight=True, one_rule=True, lying="half")
    opening = backend.opening()
    state = classify_task(
        _Original(_PARENT),
        opening.report,
        Assignment(experience="empty", targets=(TaskTarget("R0", "S.1", count=2),)),
    )
    both = json.dumps(
        {
            "program": (
                "edit(id='B', side='right', delta=4)\n"
                "edit(id='R', side='right', delta=10)\n"
                "verify()\n"
            ),
            "edit": {
                **_basis("B", "c", "e", "S.1@B@117"),
                "parameters": {"B.delta": "rule S.1: 30", "R.delta": "rule S.1: 10"},
            },
            "submit": True,
        }
    )

    trace = diagnose(state, Recorded(both, _stop("one left")), backend, _budget())

    assert (trace.outcome, trace.accepted) == ("PARTIAL", 1), trace
    assert len(trace.left) == 1 and len(trace.left[0].locations) == 2
    assert '"targets": ["S.1@B@117"]' in trace.rounds[1].shown
    assert json.loads(trace.rounds[1].shown)["last"]["accepted"] is True


def test_a_relation_that_cannot_be_measured_is_left_to_the_formal_check() -> None:
    # B 的新位旁边有一个多边形：间距量不出来，补查看不了它，留给完整检查。
    backend = Layout()
    backend.objects["P"] = ObjectView(
        object_id="P", layer=71, datatype=3, bounds=Rect(300, 0, 340, 18), polygon=True
    )

    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())

    done = (trace.outcome, trace.accepted, trace.formal_checks)
    assert done == ("COMPLETED", 1, 1), trace
    looked = _first(trace).expansion
    assert looked is not None and looked.gaps == ("unmeasured_relations",), trace
    assert (looked.exit_reason, len(looked.rounds)) == ("queries_exhausted", 0)
    assert trace.parent.objects["P"].bounds == Rect(300, 0, 340, 18)


class _Readback(Layout):
    """A backend that read back whatever the test gives, instead of the candidate."""

    def __init__(
        self, report: _Report | None, unmoved: bool = False, elsewhere: bool = False
    ) -> None:
        super().__init__()
        self.given = report
        self.unmoved = unmoved
        self.elsewhere = elsewhere

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        opening = super().read_back(candidate, verification)
        if self.unmoved:
            return replace(opening, parent=Parent(_PARENT, self.first))
        if self.elsewhere:
            # A new digest over the old shapes: not this candidate.
            return replace(opening, parent=Parent(opening.parent.digest, self.first))
        return replace(opening, report=cast(_Report, self.given))


def test_an_accepted_candidate_counts_only_when_read_back_as_one() -> None:
    # 读回的报告数不出违例（没有标记、或不是已验证的报告）：不算接受，父图不动。
    clean = cast(_Report, Layout().opening().report)
    for report in (
        replace(clean, markers=cast(Any, None)),
        replace(clean, status="UNVERIFIED"),
        replace(clean, status="INVALID", reason="report unreadable"),
    ):
        backend = _Readback(report)
        budget = _budget()

        trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)

        said = "the read-back of the accepted candidate is not a verified report: "
        assert (trace.outcome, trace.accepted) == ("UNVERIFIED", 0), trace
        assert trace.reason.startswith(said), trace.reason
        assert (trace.parent.digest, trace.parent.objects) == (_PARENT, _layout())
        assert budget.ledger.balance("drc").charged == 1
    assert "INVALID report unreadable" in trace.reason, trace.reason

    # 读回的还是原来那张父图：等于什么也没接受。
    backend = _Readback(None, unmoved=True)
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())
    assert (trace.outcome, trace.accepted) == ("UNVERIFIED", 0), trace
    assert trace.reason == "the read-back of the accepted candidate did not move the parent"
    assert trace.parent.objects == _layout()

    # 摘要变了、图形却还是原图的：读回的不是这一稿，同样不算接受。
    backend = _Readback(None, elsewhere=True)
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())
    said = "the read-back of the accepted candidate is not the candidate"
    assert (trace.outcome, trace.accepted, trace.reason) == ("UNVERIFIED", 0, said), trace
    assert (trace.parent.digest, trace.parent.objects) == (_PARENT, _layout())
    assert backend.read == [trace.rounds[0].candidate]


def test_a_turn_keeps_the_parent_the_actor_was_shown() -> None:
    # 每一轮记下提问时所站的父图：下游按原样归档，回放拿它对接受的链。
    actor = Recorded(_move("B", 4), _stop("enough"))
    backend = Layout(tight=True)
    state = _state(backend, "S.1", strategy="block_progress")

    trace = diagnose(state, actor, backend, _budget())

    assert (trace.outcome, trace.accepted) == ("PARTIAL", 1), trace
    kept = trace.rounds[0].read
    assert kept is not None, trace
    assert [turn.parent for turn in trace.rounds] == [_PARENT, kept.parent.digest]


def _judging(**given: object) -> Layout:
    """A backend whose formal check says what the test gives, on top of the true facts."""

    class Judging(Layout):
        def check(self, candidate: Candidate) -> Verification:
            return replace(super().check(candidate), **cast(Any, given))

    return Judging()


def test_a_verification_must_name_the_candidate_it_checked() -> None:
    # 正式检查说的是别的父图或别的修订，或者什么都没说：都不是对这一稿的裁决。
    for given in (
        {"parent_digest": "x" * 64},
        {"revision": "999"},
        {"parent_digest": None},
        {"revision": None},
    ):
        backend = _judging(**given)
        budget = _budget()

        trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)

        said = "the formal check names another parent or revision than the candidate's"
        assert (trace.outcome, trace.reason) == ("UNVERIFIED", said), (given, trace)
        assert (trace.accepted, backend.read) == (0, []), trace
        assert trace.parent.objects == _layout()
        assert trace.rounds[0].verdict is None
        # 答复本身留在这一轮里：没成为裁决，也原样交给下游归档。
        answer = trace.rounds[0].verification
        assert answer is not None, (given, trace)
        assert (answer.parent_digest, answer.revision) == (
            given.get("parent_digest", _PARENT),
            given.get("revision", "1"),
        ), (given, answer)


def test_a_verdict_that_decides_nothing_ends_the_loop() -> None:
    # 未验证、运行无效：不是拒绝，再问也不会变——停下并说明，不记成「未修复」。
    undecided = (("UNVERIFIED", "klayout report missing"), ("INVALID", "deck changed"))
    for status, why in undecided:
        backend = _judging(status=status, reason=why)
        actor = Recorded(_move("B", 4), _stop("give up"))

        trace = diagnose(_state(backend, "S.1"), actor, backend, _budget())

        assert (trace.outcome, len(trace.rounds)) == ("UNVERIFIED", 1), trace
        said = f"the formal check did not decide the candidate: {status}: {why}"
        assert trace.reason == said, trace.reason
        assert (trace.accepted, backend.read, len(actor.shown)) == (0, [], 1)
        assert trace.parent.objects == _layout()
        told = _first(trace).verdict
        assert told is not None and told.decision == status
    # 拒绝才是「换一稿再来」。
    backend = _judging()
    actor = Recorded(_move("A", 4), _stop("give up"))
    trace = diagnose(_state(backend, "S.1"), actor, backend, _budget())
    assert (trace.outcome, len(trace.rounds)) == ("UNREPAIRED", 2), trace


def test_a_draft_is_sent_for_a_formal_check_once() -> None:
    backend = Layout()
    again = json.dumps({"program": "p = preview()\nverify()\n"})
    budget = _budget()

    actor = Recorded(_DIALOGUE[1], again, _stop("give up"))
    trace = diagnose(_state(backend, "S.1"), actor, backend, budget)

    again = "no new evidence: this draft was already sent for a formal check"
    assert trace.reason == again, trace.reason
    counts = (len(backend.checked), trace.formal_checks, len(trace.rounds))
    assert counts == (1, 1, 2), trace
    second = trace.rounds[1]
    assert second.verdict is None and second.expansion is None
    assert budget.ledger.balance("drc").charged == 1


def test_a_malformed_verification_or_condition_is_not_a_verdict() -> None:
    backend = _judging(hard_status="REJECTED", hard_items=(("objects", "REJECTED"),))

    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())

    assert (trace.outcome, trace.accepted) == ("UNVERIFIED", 0), trace
    judged = "the formal check's evidence could not be judged: "
    assert trace.reason.startswith(judged), trace.reason
    assert trace.parent.objects == _layout()

    class Oversettled(Layout):
        def settles(self, candidate: Candidate) -> frozenset[Condition]:
            return cast(frozenset[Condition], frozenset({"authorization", "netlist"}))

    backend = Oversettled()
    budget = _budget()
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, budget)
    said = "the backend's word on the candidate could not be taken: "
    said += "ValueError: unknown condition: netlist"
    assert (trace.outcome, trace.reason) == ("UNVERIFIED", said), trace
    assert budget.ledger.balance("drc").charged == 0


def test_the_edit_history_travels_with_the_candidate() -> None:
    # 送验的稿带着从父图到它的全部草稿；试过的每一稿（撤销的也在）都留在轨迹里。
    both = json.dumps(
        {
            "program": (
                "edit(id='B', side='right', delta=4)\n"
                "undo()\n"
                "edit(id='B', side='right', delta=6)\n"
                "verify()\n"
            ),
            "edit": _basis("B", "c", "e"),
            "submit": True,
        }
    )

    backend = Layout()
    trace = diagnose(_state(backend, "S.1"), Recorded(both), backend, _budget())

    assert (trace.outcome, trace.accepted) == ("COMPLETED", 1), trace
    sent = _first(trace)
    assert [draft.revision for draft in sent.lineage] == ["2"], trace
    assert sent.candidate is not None and sent.lineage[-1] is sent.candidate.draft
    assert [draft.revision for draft in trace.attempts] == ["1", "2"], trace
    assert trace.attempts[0].objects["B"].bounds == Rect(121, 0, 211, 18)
    assert trace.attempts[1].objects["B"].bounds == Rect(123, 0, 213, 18)
    assert trace.parent.objects["B"].bounds == Rect(123, 0, 213, 18)
    # 接受之后，后端读回的那一份（新父图与它的报告）留在这一轮里。
    read = sent.read
    assert read is not None and read.parent.digest != _PARENT, trace
    assert (read.parent.objects, read.report) == (trace.parent.objects, trace.report)
    # 正式检查的答复也留在这一轮里：下游按原样归档，离线回放才重算得了裁决。
    said = sent.verification
    assert said is not None, trace
    assert (said.parent_digest, said.revision) == (_PARENT, "2"), said
    assert [(fact.rule, fact.key) for fact in said.candidate_facts or ()] == []


def test_a_check_that_answers_nothing_says_so() -> None:
    class Mute(Layout):
        def check(self, candidate: Candidate) -> Verification:
            return cast(Verification, None)

    backend = Mute()
    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, _budget())

    assert (trace.outcome, trace.accepted) == ("UNVERIFIED", 0), trace
    said = "the formal check came to nothing: it answered nothing that is a verification"
    assert trace.reason == said, trace.reason


def test_a_malformed_charge_books_nothing() -> None:
    template = _budget()
    budget = replace(template, charge=replace(template.charge, task_id=""))

    with pytest.raises(ValueError):
        diagnose(_state(Layout(), "S.1"), Recorded(_move("B", 4)), Layout(), budget)

    assert budget.ledger.events == ()


def test_a_truncated_looking_turns_a_page_before_the_check() -> None:
    # 视图一页只放一个对象：预演报对象被截断，补查翻一页把它补齐，再送验。
    backend = Layout()
    narrow = replace(_budget(), view=Limits(relations=256, objects=1))

    trace = diagnose(_state(backend, "S.1"), Recorded(_move("B", 4)), backend, narrow)

    looked = _first(trace).expansion
    assert looked is not None and looked.exit_reason == "", trace
    assert [(one.gap, one.cursor) for one in looked.rounds] == [
        ("objects_truncated", (4, 6))
    ]
    assert (trace.outcome, trace.accepted) == ("COMPLETED", 1), trace
