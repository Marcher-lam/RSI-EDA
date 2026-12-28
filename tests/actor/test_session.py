"""R10: ask the model once per decision, in a session that can be replayed."""

import json
import re
import socket
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from rsi_eda.actor.session import (
    PROMPT,
    Answer,
    ApiBudget,
    Frozen,
    Message,
    Replay,
    Request,
    Session,
    Take,
    ask,
)
from rsi_eda.runtime.budget import Charge, Ledger, Resource

_ROUTE = "frozen-model@v1"
_PARAMETERS: dict[str, object] = {"temperature": 0, "max_tokens": 2048}
_SHOWN = ("目标 R@10 的间距是 27", "上一段程序的结果：gap = 27")
_FIRST = json.dumps(
    {
        "program": (
            "gap = measure(kind='spacing', interval=[0, 18], targets=[['A', 'C'], ['B']])\n"
        )
    }
)
_SECOND = json.dumps(
    {
        "program": "edit(id='B', side='right', delta=4)\n",
        "edit": {
            "target": "R@10",
            "checkpoint": "spacing at R@10 is 27",
            "parameters": {"B.delta": "rule M1.S.1 minimum 27"},
            "expected": "spacing at R@10 becomes 31",
            "recheck": ["spacing to R at B's new right edge"],
        },
    }
)


class Scripted:
    """A service that answers from a list, and notes what it was asked."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Request] = []

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        self.asked.append(request)
        raw = self.answers.pop(0)
        return lambda: Answer(raw=raw, usage={"tokens": len(raw)})


class _Slow:
    """A service whose request starts and then does not answer in time."""

    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        self.timeouts.append(timeout)

        def waiting() -> Answer:
            raise TimeoutError(f"no answer within {timeout} seconds")

        return waiting


class _Down:
    """A service whose request cannot even be started."""

    def __init__(self, wrong: BaseException) -> None:
        self.wrong = wrong

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        raise self.wrong


class _Leaking:
    """A service whose request starts and whose waiting then breaks."""

    def __init__(self, wrong: BaseException) -> None:
        self.wrong = wrong

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        def waiting() -> Answer:
            raise self.wrong

        return waiting


class _Raw:
    """A service whose waiting returns whatever it was given, as the answer."""

    def __init__(self, answer: object) -> None:
        self.answer = answer

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        return cast(Callable[[], Answer], lambda: self.answer)


class _Costly:
    """A service that answers, reporting a cost of the test's choosing."""

    def __init__(self, usage: Mapping[str, object]) -> None:
        self.usage = usage

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        return lambda: Answer(
            raw='{"stop": "done"}', usage=cast(Mapping[str, int], self.usage)
        )


class _Halt:
    """A service whose waiting is interrupted by the host."""

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        def waiting() -> Answer:
            raise KeyboardInterrupt()

        return waiting


class _Odd(Exception):
    """An exception whose text cannot be read."""

    def __str__(self) -> str:
        raise ValueError("no text")


class _Textless(Exception):
    """An exception whose text cannot even be asked for."""

    def __str__(self) -> str:
        raise SystemExit(9)


def _budget(
    event: str, quotas: Mapping[Resource, int] | None = None
) -> tuple[ApiBudget, Ledger]:
    """An API budget booked in a fresh task ledger."""
    ledger = Ledger("task", quotas if quotas is not None else {"api": 4})
    charge = Charge(
        resource="api",
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id=event,
        purpose="act",
    )
    return ApiBudget(ledger, charge), ledger


def _timed(ticks: list[float]) -> Ledger:
    """A task ledger with one second in all, whose clock reads ``ticks`` in order."""
    return Ledger("task", {"api": 3}, seconds=1.0, clock=iter(ticks).__next__)


def _trail(ledger: Ledger) -> list[tuple[str, str]]:
    return [(event.state, event.reason) for event in ledger.events]


def _system(text: str) -> Message:
    return Message(role="system", content=text)


def _user(text: str) -> Message:
    return Message(role="user", content=text)


def _assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


def _led(takes: tuple[Take, ...]) -> list[tuple[str, str]]:
    """A recording as (request digest, response) pairs."""
    return [(take.request, take.response) for take in takes]


def _refuse_network(*args: object, **options: object) -> None:
    raise AssertionError("the network was touched")


def test_recorded_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    live = Scripted(_FIRST, _SECOND)
    session = Session(live, _ROUTE, parameters=_PARAMETERS)
    first = ask(session, _SHOWN[0], _budget("ask-1")[0])
    second = ask(session, _SHOWN[1], _budget("ask-2")[0])

    assert (first.outcome, second.outcome) == ("ANSWERED", "ANSWERED")
    decisions = [record.decision for record in (first, second)]
    kinds = [decision.kind if decision is not None else None for decision in decisions]
    assert kinds == ["query", "edit"]
    assert second.request.messages == (
        _system(PROMPT),
        _user(_SHOWN[0]),
        _assistant(_FIRST),
        _user(_SHOWN[1]),
    )
    # 录制：每次答复连同它答复的那份请求的摘要。
    recorded = _led(session.recording)
    assert recorded == [
        (first.request.digest, _FIRST),
        (second.request.digest, _SECOND),
    ]

    # 重放：同一份录制、同一份冻结配置，请求顺序与决策正文逐条一致，而且不碰网络。
    replay = Session(Replay(session.recording), _ROUTE, parameters=_PARAMETERS)
    assert replay.frozen == session.frozen
    monkeypatch.setattr(socket, "socket", _refuse_network)
    again = [
        ask(replay, shown, _budget(f"replay-{number}")[0])
        for number, shown in enumerate(_SHOWN)
    ]
    monkeypatch.undo()
    assert [(record.request.digest, record.decision) for record in again] == [
        (first.request.digest, first.decision),
        (second.request.digest, second.decision),
    ]
    assert _led(replay.recording) == recorded

    # 另一题：新的会话没有前一题的上下文。
    other = Session(Scripted(_FIRST), _ROUTE, parameters=_PARAMETERS)
    third = ask(other, _SHOWN[1], _budget("ask-3")[0])
    assert third.request.messages == (_system(PROMPT), _user(_SHOWN[1]))
    assert third.request.digest != second.request.digest


@pytest.mark.parametrize("reason", ["no_visible_match", "unconfirmed_action_side"])
def test_wide_miss_keeps_local_evidence_and_stop_available(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    from rsi_eda.actor.model_service import LocalRoute

    monkeypatch.setattr(socket, "socket", _refuse_network)
    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    frozen = route.frozen
    pending = []
    missing = "The visible target lacks edge coordinates"
    if reason == "unconfirmed_action_side":
        pending.append({"short_id": "Q-side", "question": "observe proposed_edit_side_is_editable"})
        missing = "Permission for the proposed edge is unknown"
    shown = json.dumps({
        "mode": "wide", "task_id": "task-1", "targets": ["R@edge"],
        "guidance": {"status": "miss", "miss_reason": reason, "suggestions": [], "pending": pending},
    })
    raw = json.dumps({"stop": missing})
    service = Scripted(raw)
    live = Session(service, frozen.route, frozen.prompt, parameters=frozen.parameters)
    result = ask(live, shown, _budget("missing-evidence")[0])
    assert service.asked == [route.request(shown)]
    assert result.request.messages == (_system(frozen.prompt), _user(shown))
    said = " ".join(frozen.prompt.lower().split())
    assert "a miss means only that no stored suggestion is currently available" in said
    assert "pending observations are unknown" in said
    assert "assess the local evidence independently" in said
    assert "diagnose the target from the visible geometry" in said
    assert "rule" in said and "permissions" in said
    assert result.decision and result.decision.kind == "stop"
    assert result.response == raw and result.decision.reason == missing
    replay = Session(Replay(live.recording), frozen.route, frozen.prompt, parameters=frozen.parameters)
    again = ask(replay, shown, _budget("replay")[0])
    assert (again.request, again.decision, again.usage) == (result.request, result.decision, result.usage)


def test_api_timeout() -> None:
    slow = _Slow()
    session = Session(slow, _ROUTE, parameters=_PARAMETERS)

    # 单请求超时：这次调用已经发起，记成失败并点名，额度照扣。
    ledger = Ledger("task", {"api": 3}, seconds=100.0, api_timeout=2.0)
    timed = ask(session, "first", ApiBudget(ledger, _budget("ask-1")[0].charge))
    assert (timed.outcome, timed.reason) == (
        "TIMED_OUT",
        "the request timed out: TimeoutError: no answer within 2.0 seconds",
    )
    assert slow.timeouts == [2.0]
    assert _trail(ledger) == [
        ("reserved", ""),
        ("charged", ""),
        ("started", ""),
        ("failed", "request timeout"),
    ]
    assert (ledger.balance("api").started, ledger.balance("api").completed) == (1, 0)

    # 整题的时间比单请求的短：到期算整题到期，不记到单请求头上。
    ledger = _timed([0.0, 0.0, 0.0, 0.0, 5.0, 5.0])
    shorter = ask(session, "again", ApiBudget(ledger, _budget("ask-1b")[0].charge))
    assert (shorter.outcome, shorter.state) == ("EXPIRED", "failed")
    assert _trail(ledger)[-1] == ("failed", "time exhausted")

    # 整题时间在轮到它之前就用完：不预留、不发起。
    ledger = Ledger("task", {"api": 3}, seconds=0.0)
    over = ask(session, "second", ApiBudget(ledger, _budget("ask-2")[0].charge))
    assert (over.outcome, over.reason) == (
        "NOT_BOOKED",
        "the task cannot pay for this call: time exhausted",
    )
    assert _trail(ledger) == [("denied", "time exhausted")]
    assert ledger.balance("api").started == 0

    # 整题时间在预留之后、发起之前用完：取消，额度退回，仍然没有发起。
    ledger = _timed([0.0, 0.0, 5.0])
    never = ask(session, "third", ApiBudget(ledger, _budget("ask-3")[0].charge))
    assert never.outcome == "NOT_STARTED"
    assert _trail(ledger) == [("reserved", ""), ("cancelled", "time exhausted")]
    assert ledger.balance("api").remaining == 3

    # 请求根本没能发起：与「发起后超时」在账上分得开。
    broken = Session(
        _Down(ConnectionError("connection refused")), _ROUTE, parameters=_PARAMETERS
    )
    ledger = Ledger("task", {"api": 3})
    down = ask(broken, "fourth", ApiBudget(ledger, _budget("ask-4")[0].charge))
    assert (down.outcome, down.reason) == (
        "FAILED",
        "the request could not be started: ConnectionError: connection refused",
    )
    assert _trail(ledger) == [
        ("reserved", ""),
        ("charged", ""),
        ("not_started", "ConnectionError: connection refused"),
    ]
    assert (ledger.balance("api").not_started, ledger.balance("api").started) == (1, 0)

    # 答回来了，可是整题的时间已经过了：发起过、也失败，账上说得出是整题到期。
    late = Session(Scripted(_FIRST), _ROUTE, parameters=_PARAMETERS)
    ledger = _timed([0.0, 0.0, 0.0, 0.0, 5.0, 5.0])
    expired = ask(late, "fifth", ApiBudget(ledger, _budget("ask-5")[0].charge))
    assert (expired.outcome, expired.decision) == ("EXPIRED", None)
    assert _trail(ledger)[-2:] == [("started", ""), ("failed", "time exhausted")]

    # 记录里没有凭据：声明过的秘密在发出的内容、原始返回和出错原因里都被换掉。
    secret = "sk-live-0123456789abcdef"
    leaking = _Down(ConnectionError(f"401 for https://api.example/v1?key={secret}"))
    careful = Session(
        leaking,
        _ROUTE,
        parameters={"model": "m", "api_key": secret},
        secrets=(secret,),
    )
    refused = ask(careful, f"token {secret} for the next call", _budget("ask-6")[0])
    assert refused.request.messages[-1].content == "token [REDACTED] for the next call"
    assert refused.reason == (
        "the request could not be started: ConnectionError: "
        "401 for https://api.example/v1?key=[REDACTED]"
    )
    echoing = Session(
        Scripted(json.dumps({"stop": f"out of budget for {secret}"})),
        _ROUTE,
        secrets=(secret,),
    )
    sealed = json.dumps(
        [
            refused.sealed(),
            ask(echoing, "sixth", _budget("ask-7")[0]).sealed(),
            careful.frozen.sealed(),
            echoing.frozen.sealed(),
        ]
    )
    assert secret not in sealed
    # 请求正文、出错原因、原始返回、决策理由、参数，各一处。
    assert sealed.count("[REDACTED]") == 5

    # 账本里也没有：服务出错时，账本留下的原因是脱敏之后的。
    budget, ledger = _budget("ask-8")
    ask(careful, "seventh", budget)
    booked = json.dumps(_trail(ledger))
    assert secret not in booked and "[REDACTED]" in booked, booked
    mum = _Leaking(TimeoutError(f"no answer for https://api.example/v1?key={secret}"))
    wordy = ask(Session(mum, _ROUTE, secrets=(secret,)), "eighth", _budget("ask-9")[0])
    assert (wordy.outcome, secret in wordy.reason) == ("TIMED_OUT", False), wordy
    assert "key=[REDACTED]" in wordy.reason, wordy.reason


def test_wide_single_response_budget_distinguishes_stop_from_timeout() -> None:
    from rsi_eda.actor.model_service import LocalRoute

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    frozen = route.frozen
    slow = _Slow()
    session = Session(slow, frozen.route, frozen.prompt, parameters=frozen.parameters)
    charge = _budget("wide-once")[0].charge
    shown = '{"mode":"wide","guidance":{"status":"miss"}}'
    ledger = Ledger("task", {"api": 1}, seconds=30, api_timeout=2)
    late = ask(session, shown, ApiBudget(ledger, charge))
    assert late.request == route.request(shown)
    assert (late.outcome, late.decision, late.response) == ("TIMED_OUT", None, None)
    assert _trail(ledger)[-2:] == [("started", ""), ("failed", "request timeout")]
    assert ledger.balance("api").remaining == 0
    assert not session.recording and not session.history

    expired = Ledger("task", {"api": 1}, seconds=0)
    denied = ask(session, shown, ApiBudget(expired, replace(charge, event_id="expired")))
    assert denied.outcome == "NOT_BOOKED" and denied.decision is None
    assert _trail(expired) == [("denied", "time exhausted")]
    assert slow.timeouts == [2.0]
    said = " ".join(late.request.messages[0].content.lower().split())
    assert "one response" in said and "no follow-up call" in said
    assert "name the specific missing evidence or unresolved risk" in said
    assert '{"stop":' not in said.replace(" ", "")
    assert "stop field" in said and "why it prevents a proposal" in said
    assert "a stop never requests an edit" in said


def test_the_prompt_states_what_the_model_must_know() -> None:
    said = PROMPT.lower()
    # 两种回答的样例（R07）
    assert '{"stop": "<why you stop>"}' in said
    assert (
        '{"program": "<python source>", "edit": {...}, "references": ["<advice id>"],\n'
        '   "submit": true}'
    ) in said
    basis = said[said.index("a program that calls edit"):said.index("a program that edits")]
    for word in ("target", "checkpoint", "parameters", "expected", "recheck"):
        assert f'"{word}"' in basis, word
    # 不改图的程序没有「预期」
    idle = said[said.index("a program that edits nothing"):said.index('"references" lists')]
    assert 'no "edit"' in idle and 'states no "expected" change' in idle
    # Python 子集（R08）
    allowed = said[said.index("- allowed"):said.index("- not allowed")]
    assert "augmented assignment" in allowed and "/ return" in allowed
    outside = said[said.index("not allowed"):said.index("a tool is called")]
    for word in (
        "import",
        "attribute access",
        "try / except",
        "with",
        "raise",
        "% formatting",
        "(use f-strings)",
    ):
        assert word in outside, word
    assert re.search(r"\blambda\b", said), "lambda"
    assert "range(n) costs n" in said and "at most 64 deep" in said
    # 九个工具、引用的两种写法、拒绝与失败的说法（R09）
    for tool, call in (
        ("inspect", "- inspect() returns"),
        ("inspect", 'inspect(ref="rule@key" or ["rule", "key"]'),
        ("rule", "- rule(rule_id) returns"),
        ("measure", "- measure(kind, interval, targets)"),
        ("edit", "- edit(id, side, delta)"),
        ("undo", "- undo() and reset()"),
        ("preview", "- preview() compares"),
        ("run_experience", "- run_experience(id, targets) runs"),
        ("verify", "- verify() ends"),
        ("refusal", '"<tool> refused: <reason>"'),
        ("failure", '"<tool> failed: <stage>: <exception>"'),
    ):
        assert call in said, tool
    # 起始事实没有对象 id 时先 inspect(ref=...)；大列表在 facts/index 中截断。
    assert "targets_total" in said
    assert 'inspect(ref="<exactly one listed rule@key>")' in said
    assert "do not answer with stop merely" in said
    assert "there is no print tool" in said


def test_a_replay_says_where_it_diverges() -> None:
    live = Session(Scripted(_FIRST, _SECOND, _FIRST), _ROUTE)
    for number, shown in enumerate(_SHOWN + ("third",)):
        ask(live, shown, _budget(f"a{number}")[0])

    # 第二回合看到的内容与录制时不同：在那一回合报出来，不拿别的答复顶替；
    # 录制停在原地，随后对的请求照样有答复。
    stray = Session(Replay(live.recording), _ROUTE)
    ask(stray, _SHOWN[0], _budget("c")[0])
    off = ask(stray, "something else", _budget("d")[0])
    assert off.outcome == "FAILED"
    assert "turn 2" in off.reason, off.reason
    assert "differs from the one recorded" in off.reason, off.reason
    assert (off.response, stray.history) == (None, live.history[:1])
    right = ask(stray, _SHOWN[1], _budget("e")[0])
    assert (right.outcome, right.response) == ("ANSWERED", _SECOND)
    later = ask(stray, "third again", _budget("f")[0])
    assert "turn 3" in later.reason, later.reason
    assert stray.history == live.history[:2]

    # 冻结配置不同，第一回合就对不上。
    other = Session(Replay(live.recording), "another-model@v1")
    first = ask(other, _SHOWN[0], _budget("g")[0])
    assert (first.outcome, "turn 1" in first.reason) == ("FAILED", True), first.reason
    assert other.history == ()

    # 录制用完之后再问：没有答复可放。
    spent = Session(Replay(()), _ROUTE)
    empty = ask(spent, _SHOWN[0], _budget("h")[0])
    assert (empty.outcome, empty.reason) == (
        "FAILED",
        "the request could not be started: LookupError: the recording has no more answers",
    )


def test_a_session_serves_one_task() -> None:
    shared = Session(Scripted(_FIRST, _FIRST), _ROUTE)
    ask(shared, "题一的可见输入", _budget("1")[0])
    budget, ledger = _budget("2")

    # 同一个会话拿去问另一题：发起之前就拒绝，前一题的上下文到不了那一题。
    with pytest.raises(ValueError):
        ask(
            shared,
            "题二的可见输入",
            ApiBudget(ledger, replace(budget.charge, task_id="task-2")),
        )

    assert ledger.events == ()
    assert [turn.shown for turn in shared.history] == ["题一的可见输入"]
    # 同一题的重试（换了尝试号）照常。
    again = ApiBudget(ledger, replace(budget.charge, attempt_id=2, event_id="3"))
    assert ask(shared, "题一的下半场", again).outcome == "ANSWERED"


def test_what_did_not_answer_is_not_shown_later() -> None:
    session = Session(_Slow(), _ROUTE)
    for shown in ("one", "two"):
        assert ask(session, shown, _budget(shown)[0]).outcome == "TIMED_OUT"
    broke = Session(_Leaking(SystemExit(3)), _ROUTE)
    assert ask(broke, "three", _budget("three")[0]).outcome == "FAILED"

    # 没答复的回合不进可见历史；之后拼出的请求里没有它们。
    assert (session.history, session.recording) == ((), ())
    late = Session(Scripted(_FIRST), _ROUTE)
    ledger = _timed([0.0, 0.0, 0.0, 0.0, 5.0, 5.0])
    expired = ask(late, "four", ApiBudget(ledger, _budget("four")[0].charge))
    assert (expired.outcome, expired.response, late.history) == ("EXPIRED", _FIRST, ())


def test_an_interrupt_is_raised_on_after_the_ledger_is_told() -> None:
    budget, ledger = _budget("1")

    with pytest.raises(KeyboardInterrupt):
        ask(Session(_Halt(), _ROUTE), "shown", budget)

    assert _trail(ledger)[-1] == ("failed", "interrupted: KeyboardInterrupt")
    assert (ledger.balance("api").started, ledger.balance("api").reserved) == (1, 0)
    # 连文字都问不出来的异常，也只算这次调用失败。
    odd = ask(Session(_Leaking(_Textless()), _ROUTE), "shown", _budget("2")[0])
    assert (odd.outcome, odd.reason) == ("FAILED", "the request failed: _Textless: ")


def test_an_answer_that_is_not_one_fails_the_call() -> None:
    for number, odd in enumerate((7, None, _Odd("built in the waiter"))):
        budget, ledger = _budget(str(number))
        record = ask(Session(_Raw(odd), _ROUTE), "shown", budget)
        assert (record.outcome, record.state) == ("FAILED", "failed"), record
        unanswerable = "the service answered something that is not an answer"
        assert ledger.events[-1].reason == unanswerable

    # 答复是文本，可它报的成本不是整数：同样算失败，并说出原因。
    budget, ledger = _budget("cost")
    costly = ask(Session(_Costly({"tokens": "seven"}), _ROUTE), "shown", budget)
    assert (costly.outcome, costly.state) == ("FAILED", "failed")
    because = "ValueError: a cost is named by text and counted in whole numbers"
    assert costly.reason == f"the request failed: {because}"
    assert ledger.events[-1].reason in costly.reason

    # 文本太深、读不动：是一次答复，按 R07 的样子拒绝，不把异常甩出来。
    too_deep = Session(_Raw(Answer(raw="[" * 200000)), _ROUTE)
    deep = ask(too_deep, "shown", _budget("deep")[0])
    assert (deep.outcome, deep.state) == ("ANSWERED", "completed")
    assert deep.decision is not None and deep.decision.kind == "refused"


def test_an_answer_that_is_not_a_request_is_refused_not_lost() -> None:
    session = Session(Scripted("not json at all", "[1, 2]", '{"stop": "done"}'), _ROUTE)
    first = ask(session, "one", _budget("1")[0])
    second = ask(session, "two", _budget("2")[0])
    third = ask(session, "three", _budget("3")[0])

    refused = [record.decision for record in (first, second)]
    assert [record.outcome for record in (first, second, third)] == ["ANSWERED"] * 3
    assert [
        (decision.kind, decision.part) if decision else None for decision in refused
    ] == [("refused", "response")] * 2
    why = first.decision.reason if first.decision is not None else ""
    assert why.startswith("response is not JSON")
    # 模型确实答过：原话留在历史里，下一回合它看得到。
    assert [turn.response for turn in session.history] == [
        "not json at all",
        "[1, 2]",
        '{"stop": "done"}',
    ]
    assert third.decision is not None and third.decision.kind == "stop"


def test_the_phase_decides_what_an_answer_means() -> None:
    deciding = Session(Scripted('{"submit": true}', '{"program": "verify()\\n"}'), _ROUTE)
    yes = ask(
        deciding, "candidate verified; apply to submit?", _budget("1")[0], phase="submit"
    )
    stray = ask(deciding, "again", _budget("2")[0], phase="submit")

    assert yes.decision is not None and (yes.decision.kind, yes.decision.submit) == (
        "submit",
        True,
    )
    assert stray.decision is not None and stray.decision.kind == "refused"
    sent = cast(dict[str, Any], yes.sealed()["request"])
    assert sent["phase"] == "submit"
    # 阶段进请求的身份：换一个阶段重放，第一回合就对不上。
    replayed = Session(Replay(deciding.recording), _ROUTE)
    other = ask(replayed, "candidate verified; apply to submit?", _budget("r")[0])
    assert (other.outcome, "turn 1" in other.reason) == ("FAILED", True), other.reason
    # 问法本身不对：发起之前就拒绝，不花额度。
    budget, ledger = _budget("3")
    before = deciding.history
    with pytest.raises(ValueError):
        ask(deciding, "again", budget, phase="decide")  # type: ignore[arg-type]
    assert ledger.events == () and deciding.history == before


def test_a_booking_names_its_event_and_its_request() -> None:
    session = Session(Scripted(_FIRST), _ROUTE)
    budget, ledger = _budget("ask-9")
    told = replace(budget.charge, resource="drc", purpose="whatever", input_digest="stale")
    answer = ask(session, "shown", ApiBudget(ledger, told))

    booked = ledger.events[0].request
    assert booked == replace(
        told,
        resource="api",
        input_digest=answer.request.digest,
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id="ask-9",
    )
    spent = Session(Scripted(_FIRST), _ROUTE)
    ledger = _timed([0.0, 0.0, 0.0, 0.0, 3.0, 3.0])
    slow = ask(spent, "shown", ApiBudget(ledger, _budget("ask-10")[0].charge))
    assert slow.seconds == 3.0
    assert ask(session, "again", _budget("ask-11", {"api": 0})[0]).outcome == "NOT_BOOKED"


def test_the_timeout_handed_to_a_service_is_the_tighter_one() -> None:
    slow = _Slow()
    ledger = Ledger("task", {"api": 2}, seconds=1.0, api_timeout=5.0)
    ask(Session(slow, _ROUTE), "shown", ApiBudget(ledger, _budget("1")[0].charge))
    free = _Slow()
    ask(Session(free, _ROUTE), "shown", _budget("2")[0])
    assert slow.timeouts == [pytest.approx(1.0, abs=1e-3)]
    assert free.timeouts == [None]


def test_a_record_is_plain_data_and_holds_the_cost() -> None:
    applying = json.dumps({**json.loads(_SECOND), "references": ["E7"], "submit": True})
    session = Session(Scripted(_FIRST, applying), _ROUTE, parameters=_PARAMETERS)
    answer = ask(session, "shown", _budget("ask-12")[0])
    sealed: dict[str, Any] = answer.sealed()

    assert sealed["usage"] == {"tokens": len(_FIRST)}
    assert sealed["event_id"] == "ask-12"
    assert sealed["state"] == "completed"
    sent = cast(dict[str, Any], sealed["request"])
    assert (sent["digest"], sent["phase"]) == (answer.request.digest, "act")
    assert sealed["frozen"] == session.frozen.digest
    program = cast(dict[str, Any], cast(dict[str, Any], sealed["decision"])["program"])
    assert program["source"].strip() == (
        "gap = measure(kind='spacing', interval=[0, 18], targets=[['A', 'C'], ['B']])"
    )
    assert sealed["outcome"] == "ANSWERED" and sealed["seconds"] >= 0
    json.dumps(sealed)
    # 封存的是副本：改它动不了记录。
    sealed["usage"]["tokens"] = 0
    assert answer.usage["tokens"] == len(_FIRST)
    later: dict[str, Any] = ask(session, "next", _budget("ask-13")[0]).sealed()
    assert later["decision"] == {
        "kind": "edit",
        "part": None,
        "reason": "",
        "submit": True,
        "references": ["E7"],
        "program": {
            "source": "edit(id='B', side='right', delta=4)\n",
            "basis": {
                "target": "R@10",
                "checkpoint": "spacing at R@10 is 27",
                "parameters": {"B.delta": "rule M1.S.1 minimum 27"},
                "expected": "spacing at R@10 becomes 31",
                "recheck": ["spacing to R at B's new right edge"],
            },
        },
    }
    taken = session.recording[0]
    assert (taken.request, taken.response, taken.usage) == (
        answer.request.digest,
        _FIRST,
        {"tokens": len(_FIRST)},
    )


def test_what_is_frozen_and_what_stays_a_cost() -> None:
    secret = "sk-live-0123456789abcdef"
    plain = Session(Scripted(), _ROUTE, parameters=_PARAMETERS)
    assert set(plain.frozen.sealed()) == {"route", "parameters", "prompt", "digest"}
    for changed in (
        Session(Scripted(), "other@v1", parameters=_PARAMETERS),
        Session(Scripted(), _ROUTE, parameters={**_PARAMETERS, "temperature": 1}),
        Session(Scripted(), _ROUTE, parameters=_PARAMETERS, prompt="Other instructions."),
    ):
        assert changed.frozen.digest != plain.frozen.digest
    assert Session(Scripted(), _ROUTE, parameters=_PARAMETERS).frozen == plain.frozen

    # 成本不是凭据；凭据在键名里，不在值的形状里。
    careful = Session(
        Scripted(json.dumps({"stop": "done"})),
        _ROUTE,
        parameters={
            "max_tokens": 2048,
            "tokens": 7,
            "stop_token_ids": [1],
            "api_key": secret,
            "accessToken": secret,
            "nested": {"Authorization": f"Bearer {secret}", "cookie": secret, "note": "x"},
            "safety": [secret, {"note": "y"}],
        },
        secrets=(secret,),
    )
    frozen = careful.frozen.sealed()
    assert frozen["parameters"] == {
        "max_tokens": 2048,
        "tokens": 7,
        "stop_token_ids": [1],
        "api_key": "[REDACTED]",
        "accessToken": "[REDACTED]",
        "nested": {
            "Authorization": "[REDACTED]",
            "cookie": "[REDACTED]",
            "note": "x",
        },
        "safety": ["[REDACTED]", {"note": "y"}],
    }
    shouting = Session(
        Scripted(),
        "KEYS-IN-UPPERCASE@v1",
        parameters={"API_KEY": secret},
        secrets=(secret,),
    )
    assert shouting.frozen.sealed()["parameters"] == {"API_KEY": "[REDACTED]"}
    keyed = Session(
        Scripted(), _ROUTE, parameters={"note": "x", secret: "y"}, secrets=(secret,)
    )
    keyed_parameters = cast(dict[str, object], keyed.frozen.sealed()["parameters"])
    assert list(keyed_parameters) == ["note", "[REDACTED]"]

    # 路由与提示词同样不放过；一个秘密是另一个的开头时，长的先换。
    placed = Session(
        Scripted(),
        f"service-{secret}@v1",
        prompt=f"Use {secret} wisely.",
        secrets=(secret,),
    )
    assert placed.frozen.route == "service-[REDACTED]@v1"
    assert placed.frozen.prompt == "Use [REDACTED] wisely."
    for secrets in (("sk-live", "sk-live-0123456789"), ("sk-live-0123456789", "sk-live")):
        overlap = Session(
            Scripted(), _ROUTE, prompt="use sk-live-0123456789 now", secrets=secrets
        )
        assert overlap.frozen.prompt == "use [REDACTED] now"

    # 报上来的用量是一份副本：服务事后改它，动不了记录。
    report: dict[str, object] = {"prompt_tokens": 5, "cached_tokens": 2}
    careful_service = Session(_Costly(report), _ROUTE)
    told = ask(careful_service, "shown", _budget("u")[0])
    assert told.usage == {"prompt_tokens": 5, "cached_tokens": 2}
    report["cached_tokens"] = 99
    assert told.usage["cached_tokens"] == 2
    with pytest.raises(TypeError):
        told.usage["cached_tokens"] = 0  # type: ignore[index]

    # 参数的书写顺序不改变身份；冻下来的参数是副本，之后改不动。
    assert (
        Session(Scripted(), _ROUTE, parameters={"a": 1, "b": 2}).frozen.digest
        == Session(Scripted(), _ROUTE, parameters={"b": 2, "a": 1}).frozen.digest
    )
    nested: dict[str, object] = {"temperature": 0}
    held = Frozen(route="r", parameters={"nested": nested}, prompt="p")
    nested["temperature"] = 1
    assert held.sealed()["parameters"] == {"nested": {"temperature": 0}}
    with pytest.raises(TypeError):
        plain.parameters["temperature"] = 1  # type: ignore[index]


def test_sessions_refuse_what_they_cannot_freeze() -> None:
    with pytest.raises(ValueError):
        Session(Scripted(), "  ")
    with pytest.raises(ValueError):
        Session(Scripted(), _ROUTE, prompt="")
    with pytest.raises(ValueError):
        Session(Scripted(), _ROUTE, secrets=("",))
    with pytest.raises(ValueError):
        Session(Scripted(), _ROUTE, secrets=(7,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Session(Scripted(), _ROUTE, parameters={"sample": object()})
    session = Session(Scripted(_FIRST), _ROUTE)
    for shown in ("", "   ", 7):
        with pytest.raises(ValueError):
            ask(session, shown, _budget("x")[0])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Answer(raw="fine", usage={"tokens": "seven"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        Answer(raw=7)  # type: ignore[arg-type]


def test_a_service_that_breaks_is_named_not_raised() -> None:
    budget, ledger = _budget("1")
    failed = ask(Session(_Leaking(_Odd()), _ROUTE), "shown", budget)
    assert (failed.outcome, failed.reason) == ("FAILED", "the request failed: _Odd: ")
    assert (ledger.events[-1].state, ledger.events[-1].reason) == ("failed", "_Odd: ")
    leaving = Session(_Leaking(SystemExit(7)), _ROUTE)
    left = ask(leaving, "shown", _budget("2")[0])
    assert (left.outcome, left.reason) == ("FAILED", "the request failed: SystemExit: 7")
    gone = ask(Session(_Down(SystemExit(3)), _ROUTE), "shown", _budget("3")[0])
    assert (gone.outcome, gone.state) == ("FAILED", "not_started")
    assert gone.reason == "the request could not be started: SystemExit: 3"


def test_a_turn_keeps_what_was_shown() -> None:
    session = Session(Scripted("y", "z"), _ROUTE)
    ask(session, "x", _budget("1")[0])
    ask(session, "w", _budget("2")[0])
    turns = [(turn.shown, turn.response) for turn in session.history]
    assert turns == [("x", "y"), ("w", "z")]


def test_local_route_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock

    from rsi_eda.actor import session as api

    assert "move_right" in api.WIDE_PROMPT and "translate_x" in api.WIDE_PROMPT
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v1", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1", "object": "B"})
    approval = Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    raw = '{"stop":"done"}'
    reply = stub.return_value.getresponse.return_value
    reply.status = 200
    reply.read.return_value = json.dumps({
        "model": "fixture-v1", "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
    }).encode()
    transport = LocalService(route, approval)
    session = transport.session("run-1", "task-1")
    budget = ApiBudget(Ledger("task", {"api": 1}, seconds=10, api_timeout=3), _budget("local")[0].charge)
    seen = ask(session, shown, budget)
    assert seen.outcome == "ANSWERED" and seen.response == raw, seen
    assert seen.request.digest == route.request(shown).digest == approval.request_digest
    assert seen.usage == {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50}
    assert session.frozen.parameters["weights_sha256"] == "a" * 64
    assert stub.call_args.args == ("127.0.0.1", 18082)
    method, path, body = stub.return_value.request.call_args.args
    assert method == "POST" and path == "/v1/chat/completions"
    sent = json.loads(body)
    assert sent["temperature"] == 0 and sent["max_tokens"] == 512 and sent["seed"] == 19
    assert [m["content"] for m in sent["messages"]] == [api.WIDE_PROMPT, shown]
    replay = Session(Replay(session.recording), session.frozen.route, api.WIDE_PROMPT,
                     parameters=session.frozen.parameters)
    again = ask(replay, shown, _budget("replay")[0])
    assert again.response == seen.response and again.usage == seen.usage
    assert again.decision == seen.decision and stub.call_count == 1


def test_local_approval_expiry_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v1", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    proof = Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    secret = "forbidden-fixture-secret"
    for fault in ("timeout", "connection", "late", "wrong-model", "negative", "capped",
                  "other-task", "s0", "user", "no-time", "wire", "unapproved"):
        stub.reset_mock(return_value=True, side_effect=True)
        allowed = proof
        if fault in ("s0", "user"):
            allowed = replace(proof, **{fault: "a" * 64})
        if fault == "unapproved":
            allowed = replace(proof, request_digest="0" * 64)
        task = "other" if fault == "other-task" else "task-1"
        service = LocalService(route, allowed, secret=secret)
        session = service.session("run-1", task)
        charge = replace(_budget("local")[0].charge, task_id=task)
        ticks = [0.0]
        ledger = Ledger("task", {"api": 1}, seconds=0 if fault == "no-time" else 5,
                        api_timeout=2, clock=lambda: ticks[0])
        conn = stub.return_value
        if fault == "connection":
            conn.connect.side_effect = OSError(secret)
        if fault == "wire":
            conn.request.side_effect = OSError(secret)
        if fault == "timeout":
            conn.getresponse.side_effect = TimeoutError(secret)
        answer = conn.getresponse.return_value
        answer.status = 200
        tokens = -1 if fault == "negative" else 513 if fault == "capped" else 8

        def payload(size: int) -> bytes:
            if fault == "late":
                ticks[0] += 6
            return json.dumps({"model": "wrong" if fault == "wrong-model" else route.model,
                "choices": [{"message": {"content": json.dumps({"stop": secret})}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 42, "completion_tokens": tokens, "total_tokens": 42 + tokens},
            }).encode()
        answer.read.side_effect = payload
        seen = ask(session, shown, ApiBudget(ledger, charge))
        assert secret not in (str(seen.sealed()) + str(ledger.events) + repr(service))
        if fault in ("other-task", "s0", "user", "unapproved", "no-time", "connection"):
            assert not conn.request.called and not ledger.balance("api").started
            assert seen.state == ("denied" if fault == "no-time" else "not_started")
        else:
            assert ledger.balance("api").started == 1 and conn.request.call_count == 1
            assert seen.outcome == {"timeout": "TIMED_OUT", "late": "EXPIRED"}.get(fault, "FAILED")
            assert conn.close.called
            if fault in ("wrong-model", "capped", "late"):
                assert service.received and "[REDACTED]" in service.received
                assert seen.usage["total_tokens"] == 42 + tokens
            if fault == "late":
                assert seen.usage["total_tokens"] == 50 and seen.response and "[REDACTED]" in seen.response
        assert not session.recording


def test_local_single_send(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v1", "a" * 64, "b" * 64, 18082, 512, 19)
    request = route.request(json.dumps({"mode": "wide", "task_id": "task-1"}))
    service = LocalService(route, Approval("c" * 64, "c" * 64, "c" * 64, request.digest))
    service.session("run-1", "task-1")
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    stub.return_value.request.side_effect = TimeoutError()
    wait = service.start(request, 1)
    with pytest.raises(TimeoutError):
        wait()
    with pytest.raises(ValueError, match="consumed"):
        wait()
    with pytest.raises(ValueError, match="consumed"):
        service.start(request, 1)
    assert stub.return_value.request.call_count == 1


def test_local_start_is_send_and_late_cost_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor import model_service as local

    route = local.LocalRoute("fixture-v1", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    req = route.request(shown)
    approval = local.Approval("c" * 64, "c" * 64, "c" * 64, req.digest)
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    ticks = [0.0]
    monkeypatch.setattr(local, "time", type("Ticks", (), {"monotonic": lambda: ticks[0]}))
    first = local.LocalService(route, approval)
    first.session("run-1", "task-1")
    conn = stub.return_value
    wait = first.start(req, 1)
    assert conn.request.call_count == 1 and first.started
    conn.getresponse.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        wait()
    conn.reset_mock(side_effect=True)
    conn.connect.side_effect = lambda: ticks.__setitem__(0, 2.0)
    expired = local.LocalService(route, approval)
    expired.session("run-1", "task-1")
    with pytest.raises(ConnectionError):
        expired.start(req, 1)
    assert not expired.started and not conn.request.called


def test_verified_usage_retained_without_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor import model_service as local

    route = local.LocalRoute("fixture-v1", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    approval = local.Approval("c" * 64, "c" * 64, "c" * 64, route.request(shown).digest)
    stub = MagicMock()
    ticks = [0.0]
    monkeypatch.setattr(local, "time", type("Ticks", (), {"monotonic": lambda: ticks[0]}))
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    usage = {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50}
    for fault in ("late", "length"):
        def payload(n: int) -> bytes:
            if fault == "late":
                ticks[0] += 3
            return json.dumps({"model": route.model, "usage": usage, "choices": [
                {"message": {"content": '{"stop":"hold"}'},
                 "finish_reason": "stop" if fault == "late" else "length"}]}).encode()
        response = stub.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = payload
        session = local.LocalService(route, approval).session("run-1", "task-1")
        budget = ApiBudget(Ledger("task", {"api": 1}, seconds=10, api_timeout=2), _budget("a")[0].charge)
        decision = ask(session, shown, budget)
        assert decision.outcome == ("TIMED_OUT" if fault == "late" else "FAILED")
        assert decision.sealed()["usage"] == usage and not session.recording
        assert not decision.decision and not decision.response


def test_escaped_secret_stays_redacted() -> None:
    secret = "secret-0123"
    raw = r'{"stop":"secr\u0065t-0123"}'
    session = Session(Scripted(raw), "fixture", secrets=[secret])
    seen = ask(session, "visible", _budget("escape")[0])
    assert secret not in str(seen.sealed())
    assert session.recording[0].response == '{"stop": "[REDACTED]"}'
    assert seen.decision and seen.decision.reason == "[REDACTED]"


def test_answer_after_api_deadline_is_not_task_expiry() -> None:
    ticks = iter((0.0, 0.0, 0.0, 0.0, 3.0))
    ledger = Ledger("task", {"api": 1}, seconds=5.0, api_timeout=2.0,
                    clock=lambda: next(ticks, 3.0))
    session = Session(Scripted(_FIRST), _ROUTE)
    result = ask(session, "visible", ApiBudget(ledger, _budget("a")[0].charge))
    assert result.outcome == "TIMED_OUT" and result.response == _FIRST
    assert result.usage == {"tokens": len(_FIRST)} and result.decision is None
    assert not session.recording and not session.history


def test_local_response_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v3", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    approval = Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    secret = "private-fixture-value"
    content = json.dumps({"stop": secret})
    usage = dict(prompt_tokens=4, completion_tokens=2, total_tokens=6)
    body = {"model": route.model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    valid = dict(body, usage=usage)
    for status, payload, stage, known, has_content in (
        (503, {"error": secret}, "http", False, False),
        (401, valid, "http", False, False),
        (200, b"malformed", "protocol", False, False),
        (200, b'{"usage": {}, ' + json.dumps(valid).encode()[1:], "protocol", False, False),
        (200, {"usage": usage}, "protocol", True, False),
        (200, dict(valid, model="other"), "protocol", True, True),
        (200, body, "usage", False, True),
        (200, dict(body, usage=dict(usage, total_tokens=7)), "usage", False, True),
        (200, valid, "complete", True, True),
    ):
        stub = MagicMock()
        monkeypatch.setattr(http.client, "HTTPConnection", stub)
        resp = stub.return_value.getresponse.return_value
        resp.status = status
        resp.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        service = LocalService(route, approval, secret=secret)
        session = service.session("run-1", "task-1")
        book = Ledger("task", {"api": 1}, seconds=5, api_timeout=2)
        result = ask(session, shown, ApiBudget(book, _budget("receipt")[0].charge))
        receipt = service.receipt
        assert receipt and receipt.stage == stage and receipt.http_status == status
        assert receipt.started and not receipt.timed_out and 0 <= receipt.elapsed_seconds <= result.seconds
        assert receipt.usage_known is known and result.usage == (usage if known else {})
        assert bool(service.received) is has_content
        if has_content:
            assert service.received == '{"stop": "[REDACTED]"}'
        assert secret not in str((receipt, service.received, result.sealed(), book.events))
        assert result.state == ("completed" if stage == "complete" else "failed")
        assert bool(session.recording) == (stage == "complete")
        assert stub.return_value.request.call_count == 1
        if status != 200:
            assert not resp.read.called and str(status) in result.reason


def test_local_transport_failure_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v3", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    request = route.request(shown)
    approval = Approval("f" * 64, "f" * 64, "f" * 64, request.digest)
    secret = "private-transport-secret"
    for point, stage, status in (("constructor", "connect", None), ("connect", "connect", None),
                                 ("request", "send", None), ("getresponse", "receive", None),
                                 ("read", "receive", 200)):
        for error in (TimeoutError(secret), OSError(secret)):
            stub = MagicMock()
            monkeypatch.setattr(http.client, "HTTPConnection", stub)
            conn = stub.return_value
            resp = conn.getresponse.return_value
            resp.status = 200
            if point == "constructor":
                stub.side_effect = error
            else:
                getattr(resp if point == "read" else conn, point).side_effect = error
            service = LocalService(route, approval, secret=secret)
            session = service.session("run-1", "task-1")
            book = Ledger("task", {"api": 1}, seconds=5, api_timeout=2)
            result = ask(session, shown, ApiBudget(book, _budget("transport")[0].charge))
            rec = service.receipt
            assert rec and rec.stage == stage and rec.http_status == status, point
            assert rec.timed_out == isinstance(error, TimeoutError) and not rec.usage_known
            assert rec.started == service.started == (stage != "connect")
            assert result.state == ("failed" if rec.started else "not_started")
            assert result.outcome == ("TIMED_OUT" if rec.started and rec.timed_out else "FAILED")
            assert book.balance("api").charged == 1 and not session.recording
            assert secret not in str((result.sealed(), rec, book.events)) and result.usage == {}
            with pytest.raises(ValueError, match="consumed"):
                service.start(request, 1)
            assert stub.call_count == 1 and conn.request.call_count == int(rec.started)
            assert point == "constructor" or conn.close.called


def test_local_preparation_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor import model_service as local

    route = local.LocalRoute("fixture-v3", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    proof = local.Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    service = local.LocalService(route, proof)
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    clock = MagicMock()
    clock.monotonic.side_effect = [0.0, 3.0, 3.0]
    monkeypatch.setattr(local, "time", clock)
    session = service.session("run-1", "task-1")
    budget = ApiBudget(Ledger("task", {"api": 1}, seconds=5, api_timeout=2), _budget("prepare")[0].charge)
    result = ask(session, shown, budget)
    assert result.state == "not_started" and not stub.called
    assert service.receipt and service.receipt.stage == "prepare" and service.receipt.timed_out
    assert not service.receipt.started and service.receipt.elapsed_seconds == 3


@pytest.mark.parametrize("point", ["connect", "send", "http", "receive", "complete"])
def test_cleanup_cannot_mask_transport(monkeypatch: pytest.MonkeyPatch, point: str) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v3", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    approval = Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    secret = "private-wire-credential"
    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    conn = stub.return_value
    resp = conn.getresponse.return_value
    conn.close.side_effect = OSError(secret)
    resp.close.side_effect = OSError(secret)
    resp.status = 503 if point == "http" else 200
    counts = dict(prompt_tokens=4, completion_tokens=2, total_tokens=6)
    resp.read.return_value = json.dumps({"model": route.model, "usage": counts,
        "choices": [{"message": {"content": '{"stop":"done"}'}, "finish_reason": "stop"}]}).encode()
    if point == "connect":
        conn.connect.side_effect = OSError(secret)
    if point == "send":
        conn.request.side_effect = OSError(secret)
    if point == "receive":
        resp.read.side_effect = OSError(secret)
    service = LocalService(route, approval, secret=secret)
    book = Ledger("task", {"api": 1}, seconds=5, api_timeout=2)
    result = ask(service.session("run-1", "task-1"), shown, ApiBudget(book, _budget("close")[0].charge))
    assert result.state == {"connect": "not_started", "complete": "completed"}.get(point, "failed")
    assert service.receipt and service.receipt.stage == point and service.receipt.cleanup_failed
    assert result.usage == (counts if point == "complete" else {})
    assert secret not in str((result.sealed(), service.receipt, book.events))
    assert conn.request.call_count == int(point != "connect") == book.balance("api").started


def test_local_short_read_cannot_authorize_an_action(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from io import BytesIO
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture-v3", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = json.dumps({"mode": "wide", "task_id": "task-1"})
    proof = Approval("f" * 64, "f" * 64, "f" * 64, route.request(shown).digest)
    raw = json.dumps({"model": route.model, "usage": dict(prompt_tokens=4, completion_tokens=2, total_tokens=6),
                      "choices": [{"message": {"content": '{"stop":"done"}'}, "finish_reason": "stop"}]}).encode()
    for missing in (1, 0):
        stub = MagicMock()
        monkeypatch.setattr(http.client, "HTTPConnection", stub)
        socket_stub = MagicMock()
        header = f"HTTP/1.1 200 OK\r\nContent-Length: {len(raw)+missing}\r\n\r\n"
        socket_stub.makefile.return_value = BytesIO(header.encode() + raw)
        resp = http.client.HTTPResponse(socket_stub)
        resp.begin()
        stub.return_value.getresponse.return_value = resp
        svc = LocalService(route, proof)
        session = svc.session("run-1", "task-1")
        book = Ledger("task", {"api": 1}, seconds=5, api_timeout=2)
        result = ask(session, shown, ApiBudget(book, _budget("short")[0].charge))
        assert result.state == ("failed" if missing else "completed")
        assert svc.receipt and svc.receipt.http_status == 200
        assert svc.receipt.stage == ("receive" if missing else "complete")
        assert bool(session.recording) == svc.receipt.usage_known == (not missing)
        assert (svc.received is None) == bool(missing)
        assert stub.return_value.request.call_count == book.balance("api").charged == 1


def _wide_language(grammar: str) -> re.Pattern[str]:
    """Read the wire grammar's acyclic GBNF subset independently, without a model."""
    rules = dict(line.split(" ::= ", 1) for line in grammar.splitlines())
    token = re.compile(r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|[a-z][a-z0-9-]*|[()|*+?]')

    def expand(name: str) -> str:
        pieces = []
        source = rules[name]
        assert not token.sub("", source).strip(), source
        for part in token.findall(source):
            if part.startswith('"'):
                pieces.append(re.escape(json.loads(part)))
            elif part[0].isalpha():
                pieces.append(expand(part))
            else:
                pieces.append(part)
        return "(?:" + "".join(pieces) + ")"

    return re.compile(expand("root"))


def _wide_example() -> tuple[str, str]:
    target = 'G@[(4, 8), (6, 8)]'
    shown = json.dumps(dict(mode="wide", task_id="task-1", targets=[target], objects=[
        dict(role="island", actions=["move_edge"], protected=False),
        dict(role="rail", actions=["translate_x"], protected=False),
        dict(role="fixed", actions=["translate_x"], protected=True),
    ]))
    proposal = dict(program="edit('island', 'move_left', -2)\nverify()", edit=dict(
        target=target, checkpoint="gap 7", parameters={"island.delta": "margin to limit"},
        expected="increase gap", recheck=["local gap", "clearance"]), references=[], submit=True)
    raw = json.dumps(proposal, separators=(",", ":"))
    return shown, raw


def test_wide_edit_uses_object_role_when_a_net_is_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.actor.model_service import LocalRoute

    monkeypatch.setattr(socket, "socket", _refuse_network)
    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    example, raw = _wide_example()
    view = json.loads(example)
    view["connectivity"] = {"net_semantics": "electrical"}
    for obj in view["objects"]:
        obj["net"] = "shared_wire"
    shown = json.dumps(view)
    frozen = route.frozen
    session = Session(Scripted(raw), frozen.route, frozen.prompt, parameters=frozen.parameters)
    result = ask(session, shown, _budget("role")[0])
    assert result.request == route.request(shown)
    assert result.decision and result.decision.kind == "edit" and result.response == raw
    grammar = result.request.grammar
    assert grammar
    language = _wide_language(grammar)
    assert language.fullmatch(raw)
    assert not language.fullmatch(raw.replace("edit('island',", "edit('shared_wire',"))
    assert not language.fullmatch(raw.replace("island", "shared_wire"))
    instructions = " ".join(result.request.messages[0].content.lower().split())
    assert "use the object's role as the edit id" in instructions
    assert "connectivity.net_semantics" in instructions
    assert "mechanism (electrical), net names the electrical connection" in instructions
    assert "transfer (placement), net identifies a placement and polygon" in instructions
    assert "source identifies a shared definition" in instructions
    assert "which target edge" in instructions and "edge_index" in instructions
    replay = Session(Replay(session.recording), frozen.route, frozen.prompt, parameters=frozen.parameters)
    again = ask(replay, shown, _budget("role-replay")[0])
    assert (again.request, again.decision, again.usage) == (result.request, result.decision, result.usage)


@pytest.mark.parametrize("choice", ["stop", "edit"])
def test_wide_unknown_connections_preserve_one_independent_decision(choice: str) -> None:
    from rsi_eda.actor.model_service import LocalRoute

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    example, edit = _wide_example()
    view = json.loads(example)
    view["connectivity"] = {"net_semantics": "placement", "status": "unknown"}
    shown = json.dumps(view)
    raw = '{"stop":"Cannot establish whether contact is permitted"}' if choice == "stop" else edit
    service = Scripted(raw)
    frozen = route.frozen
    session = Session(service, frozen.route, frozen.prompt, parameters=frozen.parameters)
    budget, ledger = _budget("unknown", {"api": 1})
    result = ask(session, shown, budget)
    assert service.asked == [route.request(shown)]
    assert result.request.digest != route.request(example).digest
    assert result.request.grammar == route.request(example).grammar
    assert result.request.grammar and _wide_language(result.request.grammar).fullmatch(raw)
    assert result.decision and result.decision.kind == choice
    assert ledger.balance("api").remaining == 0
    instructions = " ".join(result.request.messages[0].content.lower().split())
    assert "only declared components" in instructions and "nonconductive" in instructions
    assert "missing or unknown" in instructions
    assert "never infer intended connections from placement names, shared sources or contact" in instructions


def test_wide_grammar_rejects_mixed_and_malformed_replies() -> None:
    from rsi_eda.actor.model_service import LocalRoute

    shown, raw = _wide_example()
    grammar = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19).request(shown).grammar
    assert grammar
    language = _wide_language(grammar)
    assert language.fullmatch(raw) and language.fullmatch('{"stop":"不能确定净距"}')
    assert language.fullmatch(raw.replace("island", "rail").replace("move_left", "translate_x"))
    for bad in (
        raw[:-1], raw.replace("island", "ROLE"), raw.replace(json.loads(raw)["edit"]["target"], "rule@key"),
        raw.replace("island.delta", "rail.delta"), raw.replace("island", "fixed"),
        raw.replace("move_left", "translate_x"), raw.replace("move_left", "publish"),
        raw.replace("-2", "0"), raw.replace("verify()", "reset()"),
        raw.replace("edit('island', 'move_left', -2)\\nverify()", "diagnose"),
        raw.replace('},"expected"', ',"expected"').replace('},"references"', '}},"references"'),
        '{"stop":""}', '{"stop":"x","submit":true}', '{"stop":"x",' + raw[1:],
    ):
        assert not language.fullmatch(bad), bad


def test_wide_grammar_quotes_and_isolates_identifiers() -> None:
    from rsi_eda.actor.model_service import LocalRoute

    shown, raw = _wide_example()
    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    request = route.request(shown)
    grammar = request.grammar
    assert grammar
    sibling = route.request(shown.replace("island", "sibling"))
    assert sibling.grammar and "island" not in sibling.grammar and "sibling" not in grammar
    assert sibling.digest != request.digest
    # A punctuation-bearing identifier must stay one literal at both quoting layers.
    odd = """node'"| [A-Z]"""
    with_odd_key = route.request(shown.replace("island", json.dumps(odd)[1:-1]))
    assert with_odd_key.grammar
    other = json.loads(raw)
    other["program"] = f"edit({odd!r}, 'move_left', -2)\nverify()"
    other["edit"]["parameters"] = {odd + ".delta": "margin"}
    assert _wide_language(with_odd_key.grammar).fullmatch(json.dumps(other, separators=(",", ":")))
    assert not _wide_language(with_odd_key.grammar).fullmatch(raw)


@pytest.fixture
def chat_stub(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    import http.client

    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    monkeypatch.setattr(socket, "socket", _refuse_network)
    return stub


def test_wide_constrained_recording(chat_stub: MagicMock) -> None:
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    shown, raw = _wide_example()
    request = route.request(shown)
    proof = Approval("f"*64, "f"*64, "f"*64, request.digest)
    response = chat_stub.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps({
        "model": route.model, "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 70, "total_tokens": 150},
    }).encode()
    live = LocalService(route, proof).session("run-1", "task-1")
    book = Ledger("task", {"api": 1}, seconds=10, api_timeout=3)
    result = ask(live, shown, ApiBudget(book, _budget("grammar")[0].charge))
    assert result.decision and result.decision.kind == "edit" and result.response == raw
    sent = json.loads(chat_stub.return_value.request.call_args.args[2])
    assert "grammar" in sent and not {"tools", "json_schema", "response_format"} & sent.keys()
    grammar = sent["grammar"]
    assert grammar == cast(dict[str, object], result.sealed()["request"])["grammar"] == request.grammar
    assert request.frozen == live.frozen.digest
    assert replace(request, grammar=grammar + "\n").digest != request.digest
    frozen = live.frozen
    replay = Session(Replay(live.recording), frozen.route, frozen.prompt, parameters=frozen.parameters)
    again = ask(replay, shown, _budget("replay")[0])
    assert again.request == request and again.decision == result.decision and again.usage == result.usage
    assert chat_stub.call_count == 1


@pytest.mark.parametrize("case", ["mismatch", "unsupported", "timeout", "conflicting"])
def test_wide_no_unconstrained_retry(chat_stub: MagicMock, case: str) -> None:
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    shown = '{"mode":"wide","task_id":"task-1","targets":[],"objects":[]}'
    request = route.request(shown)
    assert request.grammar and _wide_language(request.grammar).fullmatch('{"stop":"missing"}')
    approved = replace(request, grammar=None) if case == "mismatch" else request
    proof = Approval("d"*64, "d"*64, "d"*64, approved.digest)
    secret = "fixture-no-disclosure"
    service = LocalService(route, proof, secret=secret)
    session = service.session("run-1", "task-1")
    usage = dict(prompt_tokens=7, completion_tokens=2, total_tokens=9)
    response = chat_stub.return_value.getresponse.return_value
    response.status = 400 if case == "unsupported" else 200
    response.read.return_value = json.dumps({
        "error": {"message": "grammar not supported " + secret},
        "model": route.model, "usage": usage,
        "choices": [{"message": {"content": '{"stop":"no evidence"}'}, "finish_reason": "stop"}],
    }).encode()
    if case == "timeout":
        chat_stub.return_value.getresponse.side_effect = TimeoutError(secret)
    book = Ledger("task", {"api": 1}, seconds=10, api_timeout=2)
    result = ask(session, shown, ApiBudget(book, _budget("no-fallback")[0].charge))
    assert result.decision is None and not session.recording
    assert secret not in str((result.sealed(), service.receipt, book.events))
    if case == "mismatch":
        assert not chat_stub.called and not service.started and result.state == "not_started"
        balance = book.balance("api")
        assert (balance.charged, balance.started, balance.not_started) == (1, 0, 1)
        return
    assert result.outcome == ("TIMED_OUT" if case == "timeout" else "FAILED")
    assert result.state == "failed" and book.balance("api").charged == 1
    assert result.usage == (usage if case == "conflicting" else {})
    assert service.receipt and service.receipt.stage == {
        "timeout": "receive", "unsupported": "http", "conflicting": "protocol",
    }[case]
    assert json.loads(chat_stub.return_value.request.call_args.args[2])["grammar"] == request.grammar
    with pytest.raises(ValueError, match="consumed"):
        service.start(request, 1)
    assert chat_stub.call_count == chat_stub.return_value.request.call_count == 1


@pytest.mark.parametrize("secret", ["secret-0123", "island.delta"])
def test_wide_grammar_rejects_derived_secrets(secret: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.actor.model_service import Approval, LocalRoute, LocalService

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    frozen = route.frozen
    service = Scripted('{"stop":"unused"}')
    session = Session(service, frozen.route, frozen.prompt, parameters=frozen.parameters, secrets=[secret])
    shown = (r'{"mode":"wide","task_id":"task-1","targets":["G@\u0073ecret-0123"],'
             r'"objects":[{"role":"island","actions":["translate_x"],"protected":false}]}')
    budget, ledger = _budget("no-secret")
    with pytest.raises(ValueError, match="sensitive Wide request") as exc:
        ask(session, shown, budget)
    assert not service.asked and not ledger.events and not session.recording
    assert secret not in str(exc.value)

    # The transport also accepts prepared requests directly.
    monkeypatch.setattr(socket, "socket", _refuse_network)
    prepared = route.request(shown)
    proof = Approval("d"*64, "d"*64, "d"*64, prepared.digest)
    local = LocalService(route, proof, secret=secret)
    local.session("run-1", "task-1")
    with pytest.raises(ValueError, match="sensitive Wide request"):
        local.start(prepared, 1)
    assert not local.started and local.receipt is None


@pytest.fixture
def flash_stub(chat_stub: MagicMock, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    import http.client

    https = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", https)
    https.return_value.getresponse.return_value.status = 200
    return https


def test_deepseek_recorded_decision(flash_stub: MagicMock, chat_stub: MagicMock) -> None:
    from rsi_eda.actor.model_service import DeepSeekApproval, DeepSeekRoute, DeepSeekService

    shown, raw = _wide_example()
    route = DeepSeekRoute(max_tokens=384)
    request = route.request(shown)
    proof = DeepSeekApproval("c"*64, "c"*64, "c"*64, request.digest)
    secret = "synthetic-header-only"
    service = DeepSeekService(route, proof, secret=secret)
    session = service.session("run-1", "task-1")
    usage = dict(prompt_tokens=80, completion_tokens=70, total_tokens=150,
                 prompt_cache_hit_tokens=48, prompt_cache_miss_tokens=32)
    flash_stub.return_value.getresponse.return_value.read.return_value = json.dumps({
        "model": "deepseek-flash", "usage": usage,
        "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
    }).encode()
    book = Ledger("task", {"api": 1}, seconds=10, api_timeout=3)
    result = ask(session, shown, ApiBudget(book, _budget("flash")[0].charge))
    assert result.decision and result.decision.kind == "edit" and result.response == raw
    assert result.request == request and result.usage == usage
    frozen = session.frozen
    assert frozen.digest == request.frozen and request.grammar is None
    assert frozen.parameters["endpoint"] == "https://api.deepseek.com/chat/completions"
    assert frozen.parameters["retention"] == "external-provider"
    assert "JSON" in frozen.prompt and "recheck" in frozen.prompt
    assert replace(route, max_tokens=385).request(shown).digest != request.digest
    assert flash_stub.call_args.args == ("api.deepseek.com",)
    assert 0 < flash_stub.call_args.kwargs["timeout"] <= 3
    call = flash_stub.return_value.request.call_args
    assert call.args[:2] == ("POST", "/chat/completions")
    assert call.kwargs["headers"]["Authorization"] == "Bearer " + secret
    assert json.loads(call.args[2]) == {
        "model": "deepseek-flash", "stream": False, "max_tokens": 384,
        "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": frozen.prompt}, {"role": "user", "content": shown}],
    }
    assert secret not in str((call.args, frozen.sealed(), result.sealed(), book.events, session.recording))
    replay = Session(Replay(session.recording), frozen.route, frozen.prompt, parameters=frozen.parameters)
    again = ask(replay, shown, _budget("flash-replay")[0])
    assert again.decision == result.decision and again.usage == result.usage
    assert flash_stub.call_count == flash_stub.return_value.request.call_count == 1
    assert not chat_stub.called


def test_deepseek_disclosure_boundary(flash_stub: MagicMock, chat_stub: MagicMock) -> None:
    from rsi_eda.actor.model_service import (
        Approval, DeepSeekApproval, DeepSeekRoute, DeepSeekService, LocalRoute, LocalService,
    )

    secret = "synthetic-header-only"
    shown = r'{"mode":"wide","task_id":"task-1","extra":"\u0073ynthetic-header-only"}'
    route = DeepSeekRoute(512)
    request = route.request(shown)
    proof = DeepSeekApproval("d"*64, "d"*64, "d"*64, request.digest)
    local = LocalRoute("fixture", "a"*64, "b"*64, 18082, 512, 19)
    old = Approval(proof.manifest, proof.user, proof.s0, request.digest)
    with pytest.raises(ValueError):
        DeepSeekService(route, cast(DeepSeekApproval, old), secret=secret)
    with pytest.raises(ValueError):
        LocalService(cast(LocalRoute, route), old, secret=secret)
    with pytest.raises(ValueError):
        LocalService(local, proof, secret=secret)
    for limit in (0, True, 4097):
        with pytest.raises(ValueError):
            DeepSeekRoute(limit)
    for invalid in ("", " ", "fake\nheader"):
        with pytest.raises(ValueError):
            DeepSeekService(route, proof, secret=invalid)
    service = DeepSeekService(route, proof, secret=secret)
    session = service.session("run-1", "task-1")
    budget, ledger = _budget("escaped")
    with pytest.raises(ValueError, match="sensitive Wide request"):
        ask(session, shown, budget)
    with pytest.raises(ValueError, match="sensitive Wide request"):
        service.start(request, 2)
    assert not ledger.events and not session.recording
    safe, _ = _wide_example()
    good = replace(proof, request_digest=route.request(safe).digest)
    for bad in (replace(good, user=""), replace(good, s0="e"*64),
                replace(good, request_digest=local.request(safe).digest)):
        denied = DeepSeekService(route, bad, secret=secret)
        denied.session("run-1", "task-1")
        with pytest.raises(ValueError):
            denied.start(route.request(safe), 2)
    assert not flash_stub.called and not chat_stub.called


@pytest.mark.parametrize("case", [
    "connect", "send", "timeout", "redirect", "throttle", "empty", "truncated", "conflict",
    "duplicate", "echo", "broken-echo", "wrong-model", "cache", "missing", "wrong-role", "tool",
])
def test_deepseek_no_retry(flash_stub: MagicMock, chat_stub: MagicMock, case: str) -> None:
    from rsi_eda.actor.model_service import DeepSeekApproval, DeepSeekRoute, DeepSeekService

    secret = "synthetic-header-only"
    shown, _ = _wide_example()
    route = DeepSeekRoute(512)
    request = route.request(shown)
    proof = DeepSeekApproval("a"*64, "a"*64, "a"*64, request.digest)
    service = DeepSeekService(route, proof, secret=secret)
    session = service.session("run-1", "task-1")
    conn = flash_stub.return_value
    response = conn.getresponse.return_value
    response.status = {"redirect": 307, "throttle": 429}.get(case, 200)
    content = {
        "empty": " ", "duplicate": '{"stop":"a","stop":"b"}',
        "echo": r'{"stop":"\u0073ynthetic-header-only"}',
        "broken-echo": r'{"stop":"\u0073ynthetic-header-only"',
    }.get(case, '{"stop":"missing placement evidence"}')
    usage = dict(prompt_tokens=7, completion_tokens=2, total_tokens=9)
    message: dict[str, object] = {"role": "system" if case == "wrong-role" else "assistant", "content": content}
    if case == "tool":
        message["tool_calls"] = [{"id": "x"}]
    response.read.return_value = json.dumps({
        "model": "other" if case == "wrong-model" else route.model,
        "error": {"message": secret} if case == "conflict" else None,
        "choices": [{"message": message, "finish_reason": "length" if case == "truncated" else "stop"}],
        "usage": None if case == "missing" else
        dict(usage, prompt_cache_hit_tokens=True, prompt_cache_miss_tokens=6) if case == "cache" else usage,
    }).encode()
    if case == "connect":
        conn.connect.side_effect = TimeoutError(secret)
    if case == "send":
        conn.request.side_effect = OSError(secret)
    if case == "timeout":
        conn.getresponse.side_effect = TimeoutError(secret)
    book = Ledger("task", {"api": 1}, seconds=10, api_timeout=2)
    result = ask(session, shown, ApiBudget(book, _budget("flash-failure")[0].charge))
    assert not result.decision and not session.recording
    assert result.state == ("not_started" if case == "connect" else "failed")
    assert service.receipt and service.receipt.timed_out == (case in {"timeout", "connect"})
    assert result.usage == ({} if case in {"connect", "send", "timeout", "redirect", "throttle", "missing"} else usage)
    assert book.balance("api").charged == 1 and service.started == (case != "connect")
    assert secret not in str((service.received, result.sealed(), service.receipt, book.events))
    if case in ("echo", "broken-echo"):
        assert "ynthetic-header-only" not in str(service.received)
    with pytest.raises(ValueError, match="consumed"):
        service.start(request, 2)
    assert flash_stub.call_count == 1 and conn.request.call_count == int(service.started)
    assert not chat_stub.called


@pytest.mark.parametrize("tail", [', "extra":"clean"}', ''])
def test_deepseek_ambiguous_input_never_enters_receipt(tail: str, flash_stub: MagicMock) -> None:
    from rsi_eda.actor.model_service import DeepSeekApproval, DeepSeekRoute, DeepSeekService

    shown = r'{"mode":"wide","task_id":"task-1","extra":"\u0073ynthetic-header-only"' + tail
    route = DeepSeekRoute(512)
    request = route.request(shown)
    proof = DeepSeekApproval("c"*64, "c"*64, "c"*64, request.digest)
    service = DeepSeekService(route, proof, secret="synthetic-header-only")
    session = service.session("run-1", "task-1")
    budget, ledger = _budget("ambiguous")
    with pytest.raises(ValueError, match="invalid external input"):
        ask(session, shown, budget)
    with pytest.raises(ValueError, match="invalid external input"):
        service.start(request, 2)
    assert not ledger.events and not session.recording and not flash_stub.called


def test_deepseek_service_cannot_switch_scope(flash_stub: MagicMock) -> None:
    from rsi_eda.actor.model_service import (
        Approval, DeepSeekApproval, DeepSeekRoute, DeepSeekService, LocalRoute, LocalService,
    )

    shown, _ = _wide_example()
    route = DeepSeekRoute(512)
    local = LocalRoute("fixture", "a"*64, "b"*64, 18082, 512, 19)
    proof = DeepSeekApproval("d"*64, "d"*64, "d"*64, route.request(shown).digest)
    old = Approval(proof.manifest, proof.user, proof.s0, proof.request_digest)
    inside = LocalService(local, old, secret="fake-local")
    outside = DeepSeekService(route, proof, secret="fake-external")
    for service, other, grant in ((inside, route, proof), (outside, local, old)):
        with pytest.raises(AttributeError):
            setattr(service, "route", other)
        with pytest.raises(AttributeError):
            setattr(service, "approval", grant)
    assert not flash_stub.called


def test_deepseek_immutable_options_and_no_canned_stop() -> None:
    from rsi_eda.actor.model_service import DeepSeekRoute

    route = DeepSeekRoute(384)
    frozen = route.frozen
    exported = cast(dict[str, Any], frozen.sealed()["parameters"])
    for key in ("thinking", "response_format"):
        if isinstance(exported[key], dict):
            exported[key]["type"] = "altered"
        else:
            exported[key] = "altered"
    assert frozen.sealed() == route.frozen.sealed()
    assert '{"stop":' not in frozen.prompt.replace(" ", "")
    assert "why it prevents a proposal" in frozen.prompt


def _flash_charge(limit: float = 1.0) -> tuple[Session, ApiBudget, str]:
    from rsi_eda.actor.model_service import DeepSeekApproval, DeepSeekRoute, DeepSeekService

    route = DeepSeekRoute(512)
    shown, _ = _wide_example()
    proof = DeepSeekApproval("a"*64, "a"*64, "a"*64, route.request(shown).digest)
    service = DeepSeekService(route, proof, secret="synthetic-header-only")
    ledger = Ledger("task", {"api": 1}, seconds=10, api_timeout=limit)
    return service.session("run-1", "task-1"), ApiBudget(ledger, _budget("clock")[0].charge), shown


def test_flash_charge_to_send_deadline(monkeypatch: pytest.MonkeyPatch, flash_stub: MagicMock) -> None:
    import time
    from rsi_eda.actor import model_service

    session, budget, shown = _flash_charge()
    # A CPU pause between the ledger charge and the first service instruction.
    clock = MagicMock()
    clock.monotonic.side_effect = lambda: time.monotonic() + 2
    monkeypatch.setattr(model_service, "time", clock)
    result = ask(session, shown, budget)
    assert result.state == "not_started"
    assert not flash_stub.called and not session.recording
    assert budget.ledger.balance("api").charged == 1


@pytest.mark.parametrize("phase", ["dns", "addresses", "tls", "before-send"])
def test_flash_bounded_connect(
    phase: str, monkeypatch: pytest.MonkeyPatch, flash_stub: MagicMock
) -> None:
    import threading
    import time
    from rsi_eda.actor import model_service

    session, budget, shown = _flash_charge(0.2)
    conn = flash_stub.return_value
    finished = threading.Event()
    release = threading.Event()
    attempts: list[float] = []
    sock = MagicMock()
    addr = ("192.0.2.1", 443)
    ticks = [0.0]
    clock = MagicMock()
    clock.monotonic.side_effect = lambda: time.monotonic() + ticks[0]
    monkeypatch.setattr(model_service, "time", clock)

    def resolve(*args: object, **kwargs: object) -> list[object]:
        if phase == "dns":
            release.wait(2)
        return [(2, 1, 6, "", addr)] * 3

    def dial(address: object) -> None:
        attempts.append(sock.settimeout.call_args.args[0])
        if phase == "addresses":
            ticks[0] += 0.12
            raise OSError("offline unreachable")

    def connect() -> None:
        try:
            if phase == "before-send":
                ticks[0] += 1
                return
            conn._create_connection(("api.deepseek.com", 443), 0.2, None)
            if phase == "tls":
                release.wait(2)
        finally:
            finished.set()

    sock.connect.side_effect = dial
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", MagicMock(return_value=sock))
    conn.connect.side_effect = connect
    start = time.monotonic()
    try:
        result = ask(session, shown, budget)
        assert time.monotonic() - start < 1.25
        assert result.state == "not_started" and not conn.request.called
    finally:
        release.set()
        assert finished.wait(1)
    assert not conn.request.called
    if phase == "addresses":
        assert len(attempts) == 2 and 0 < attempts[1] < 0.09 < attempts[0] <= 0.2
    else:
        assert len(attempts) == int(phase == "tls")


@pytest.mark.parametrize("point", ["connect", "send", "http", "protocol", "decision"])
def test_flash_failed_request_closes_gate(point: str, flash_stub: MagicMock) -> None:
    from rsi_eda.actor import model_service as ms

    gate = ms.DispatchGate()
    route = ms.DeepSeekRoute(512)
    shown, _ = _wide_example()
    proof = ms.DeepSeekApproval("a"*64, "a"*64, "a"*64, route.request(shown).digest)
    first, second = [ms.DeepSeekService(route, proof, secret="fixture-only", gate=gate) for _ in range(2)]
    conn = flash_stub.return_value
    response = conn.getresponse.return_value
    response.status = 500 if point == "http" else 200
    response.read.return_value = b"bad" if point == "protocol" else json.dumps({
        "model": route.model, "usage": dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        "choices": [{"message": {"content": "{}", "role": "assistant"}, "finish_reason": "stop"}],
    }).encode()
    if point == "connect":
        conn.connect.side_effect = OSError()
    if point == "send":
        conn.request.side_effect = OSError()
    for i, service in enumerate((first, second)):
        _, budget, _ = _flash_charge()
        result = ask(service.session("run-1", "task-1"), shown, budget)
        if not i and point == "decision":
            assert result.decision and result.decision.kind == "refused"
        else:
            assert not result.decision
        if i:
            assert result.state == "not_started" and not service.started
    assert conn.request.call_count == int(point != "connect")


@pytest.mark.parametrize("tokens", [16384, 16385])
def test_flash_input_ceiling_blocks_action(tokens: int, flash_stub: MagicMock) -> None:
    session, budget, shown = _flash_charge()
    _, raw = _wide_example()
    counts = dict(prompt_tokens=tokens, completion_tokens=8, total_tokens=tokens + 8)
    flash_stub.return_value.getresponse.return_value.read.return_value = json.dumps({
        "model": "deepseek-flash", "usage": counts,
        "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
    }).encode()
    result = ask(session, shown, budget)
    assert result.usage == counts and flash_stub.return_value.request.call_count == 1
    if tokens > 16384:
        assert result.state == "failed" and result.outcome == "FAILED"
        assert result.decision is None and not session.recording
        assert "usage" in result.reason
    else:
        assert result.decision and result.decision.kind == "edit"


@pytest.mark.parametrize("at", ["connect", "protocol", "usage"])
def test_flash_failure_precedes_cleanup(at: str, flash_stub: MagicMock) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from rsi_eda.actor import model_service as ms

    gate = ms.DispatchGate()
    route = ms.DeepSeekRoute(512)
    shown, raw = _wide_example()
    proof = ms.DeepSeekApproval("a"*64, "a"*64, "a"*64, route.request(shown).digest)
    sessions = [ms.DeepSeekService(route, proof, secret="fixture-only", gate=gate)
                .session("run-1", "task-1") for _ in range(2)]
    failed, release = Event(), Event()

    def cleanup() -> None:
        failed.set()
        assert release.wait(3)

    first, late = MagicMock(), MagicMock()
    flash_stub.side_effect = [first, late]
    if at == "connect":
        first.connect.side_effect = OSError()
        first.close.side_effect = cleanup
    else:
        response = first.getresponse.return_value
        response.status = 200
        response.close.side_effect = cleanup
        response.read.return_value = b"!" if at == "protocol" else json.dumps({
            "model": route.model, "usage": dict(prompt_tokens=16385, completion_tokens=8, total_tokens=16393),
            "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
        }).encode()
    with ThreadPoolExecutor(1) as pool:
        early = pool.submit(ask, sessions[0], shown, _flash_charge(5)[1])
        try:
            assert failed.wait(2)
            result = ask(sessions[1], shown, _flash_charge()[1])
            assert not late.request.called and result.state == "not_started"
        finally:
            release.set()
        assert early.result().outcome == "FAILED"


@pytest.mark.parametrize("at", ["send", "receive"])
def test_flash_delayed_watchdog(
    at: str, flash_stub: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time
    from rsi_eda.actor import model_service as ms

    session, budget, shown = _flash_charge(3)
    conn = flash_stub.return_value
    shutdown = threading.Event()
    conn.sock.shutdown.side_effect = lambda _: shutdown.set()
    clock = MagicMock()
    start_thread = threading.Thread.start
    shift = [0.0]
    clock.monotonic.side_effect = lambda: time.monotonic() + shift[0]
    monkeypatch.setattr(ms, "time", clock)

    def delayed(thread: threading.Thread) -> None:
        if conn.connect.called:
            shift[0] = 2.8  # Only 0.2s left by the time the watchdog runs.
        start_thread(thread)

    monkeypatch.setattr(threading.Thread, "start", delayed)

    def blocked(*args: object, **kwargs: object) -> None:
        shutdown.wait(1)
        raise OSError("interrupted")

    (conn.request if at == "send" else conn.getresponse).side_effect = blocked
    result = ask(session, shown, budget)
    assert shutdown.is_set() and result.outcome == "TIMED_OUT"
    assert conn.request.call_count == 1
    assert 0 < conn.sock.settimeout.call_args.args[0] <= 0.2


@pytest.mark.parametrize("fault", ["response", "connection"])
def test_flash_cleanup_failure_after_valid_stop(fault: str, flash_stub: MagicMock) -> None:
    from rsi_eda.actor import model_service as ms

    route, gate = ms.DeepSeekRoute(512), ms.DispatchGate()
    shown, _ = _wide_example()
    proof = ms.DeepSeekApproval("a"*64, "a"*64, "a"*64, route.request(shown).digest)
    first, other = [ms.DeepSeekService(route, proof, secret="fixture-only", gate=gate) for _ in range(2)]
    conn = flash_stub.return_value
    response = conn.getresponse.return_value
    counts = dict(prompt_tokens=9, completion_tokens=3, total_tokens=12)
    raw = '{"stop":"insufficient evidence"}'
    response.read.return_value = json.dumps({
        "model": route.model, "usage": counts,
        "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
    }).encode()
    (response if fault == "response" else conn).close.side_effect = OSError("fixture-only")
    result = ask(first.session("run-1", "task-1"), shown, _flash_charge()[1])
    assert result.decision and result.decision.kind == "stop" and result.response == raw
    assert first.receipt and first.receipt.started and first.receipt.cleanup_failed
    assert result.usage == counts and first.usage == counts and result.state == "completed"
    late = ask(other.session("run-1", "task-1"), shown, _flash_charge()[1])
    assert late.state == "not_started" and not other.started
    assert conn.request.call_count == 1 and "fixture-only" not in str((result.sealed(), late.sealed()))


def test_preview_is_redacted_and_does_not_book_or_change_history() -> None:
    service = Scripted(_FIRST)
    session = Session(service, _ROUTE, secrets=("private-value",))
    budget, ledger = _budget("act-1")
    expected = session.request_for("show private-value", "act")
    assert "private-value" not in str(expected)
    assert not session.history and not session.recording and not ledger.events and not service.asked
    first = ask(session, "show private-value", budget)
    assert service.asked == [expected] and first.request == expected
    submit = session.request_for(_SHOWN[1], "submit")
    assert submit.phase == "submit" and submit.messages[-2] == _assistant(_FIRST)
    assert submit.messages[-1] == _user(_SHOWN[1]) and len(service.asked) == 1


def test_last_decision_tracks_this_session_even_when_no_turn_was_recorded() -> None:
    session = Session(Scripted(_FIRST), _ROUTE)
    other = Session(Scripted(), _ROUTE)
    assert session.last_decision is None and other.last_decision is None
    first = ask(session, _SHOWN[0], _budget("ask-1")[0])
    assert session.last_decision is first
    history, recording = session.history, session.recording
    failed = ask(session, _SHOWN[1], _budget("ask-2")[0])
    assert failed.outcome == "FAILED" and session.last_decision is failed
    denied = ask(session, _SHOWN[1], _budget("ask-3", {"api": 0})[0])
    assert denied.outcome == "NOT_BOOKED" and session.last_decision is denied
    assert session.history == history and session.recording == recording
    assert other.last_decision is None
    timeout = Session(_Slow(), _ROUTE)
    late = ask(timeout, "late", _budget("ask-4")[0])
    assert late.outcome == "TIMED_OUT" and timeout.last_decision is late
    assert not timeout.history and not timeout.recording


def test_last_decision_keeps_only_redacted_failure_across_caller_errors() -> None:
    session = Session(_Leaking(RuntimeError("private-value")), _ROUTE, secrets=("private-value",))
    budget, ledger = _budget("fail")
    failed = ask(session, "private-value", budget)
    assert failed.outcome == "FAILED" and session.last_decision is failed
    assert "private-value" not in str(failed.sealed())
    before = ledger.events
    foreign = replace(budget, charge=replace(budget.charge, task_id="other"))
    with pytest.raises(ValueError):
        ask(session, "next", foreign)
    assert session.last_decision is failed and ledger.events == before


def test_local_decision_contract_is_actionable_without_an_answer() -> None:
    from hashlib import sha256
    from rsi_eda.actor.model_service import DeepSeekRoute, LocalRoute

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    example, _ = _wide_example()
    request = route.request(example)
    prompt = request.messages[0].content
    assert prompt == route.frozen.prompt
    assert request.messages[1].content == example
    assert "target_edge_facts" in prompt and "max_delta" in prompt
    assert "Both submit values still require verification" in prompt
    assert '"program"' in prompt and '"submit"' in prompt and '"references"' in prompt
    assert "stop" in prompt and "why it prevents a proposal" in prompt
    assert '{"stop":' not in prompt and "island" not in prompt
    assert len(prompt) < 2693  # Previous local prompt, identical decoding budget.
    assert sha256(DeepSeekRoute(512).frozen.prompt.encode()).hexdigest() == (
        "99fd061fef2d0ed895070ddcd3706523964b74e03fbfd2389d4dd4275a24e743"
    )


@pytest.mark.parametrize("limit", [1, 9, 10, 19, 100, 307, 1002, 2147483647])
def test_wide_grammar_enforces_the_visible_delta_limit(limit: int) -> None:
    from rsi_eda.actor.model_service import LocalRoute

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    example, edit = _wide_example()
    view = dict(json.loads(example), max_delta=limit)
    req = route.request(json.dumps(view))
    assert req.grammar
    language = _wide_language(req.grammar)
    assert language.fullmatch('{"stop":"edge owner is ambiguous"}')
    boundaries = {199, 200, 299, 300, 306, 307, 308, 309, 310, 400, 999, 1000}
    for value in {*range(-110, 111), *boundaries, *(-n for n in boundaries),
                  limit, -limit, limit - 1, limit + 1, -limit - 1}:
        proposed = edit.replace("-2", str(value))
        assert bool(language.fullmatch(proposed)) == (0 < abs(value) <= limit), value
    for malformed in ("+1", "00", "01", "-0", "1.0"):
        assert not language.fullmatch(edit.replace("-2", malformed))
    assert req.grammar != route.request(json.dumps(dict(view, max_delta=limit + 1))).grammar


@pytest.mark.parametrize("missing", [
    {"max_delta": 0}, {"max_delta": -1}, {"max_delta": True}, {"max_delta": None},
    {"max_delta": 1.0}, {"max_delta": "2"}, {"targets": []}, {"objects": []},
])
def test_wide_no_legal_delta_or_target_preserves_only_stop(missing: dict[str, object]) -> None:
    from rsi_eda.actor.model_service import LocalRoute

    route = LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    shown, edit = _wide_example()
    request = route.request(json.dumps({**json.loads(shown), **missing}))
    assert request.grammar
    language = _wide_language(request.grammar)
    assert language.fullmatch('{"stop":"No justified edit"}')
    assert not language.fullmatch(edit)
    assert not language.fullmatch('{"stop":"unsafe","submit":true}')


def test_native_endpoint_decision_preserves_stop_and_failed_usage() -> None:
    from rsi_eda.actor import session as api

    shown = json.dumps({
        "targets": ["space@pair"], "max_delta": 7,
        "objects": [{"role": "tail", "protected": False, "actions": ["translate_x"]}],
        "endpoint_constraints": {"status": "known", "by_role": {"tail": [[20, 4]]},
                                 "delta_bounds": {"tail": {"translate_x": [-2, 3]}}},
    })
    edit = {"program": "edit('tail', 'translate_x', 3)\nverify()",
            "edit": {"target": "space@pair", "checkpoint": "gap 3 below 6",
                     "parameters": {"tail.delta": "6 minus 3"}, "expected": "gap 6",
                     "recheck": ["spacing"]}, "references": [], "submit": True}
    raw = json.dumps(edit)
    for i, reply in enumerate([raw.replace(", 3)", ", 4)"), raw.replace(", 3)", ", -3)"),
                               raw.replace(", 3)", ", 0)"), raw.replace("tail.delta", "wrong"),
                               raw.replace("space@pair", "another"), raw.replace("translate_x", "move_left"),
                               raw.replace("verify()", "reset()"), raw.replace("true", "true, \"submit\":false"),
                               json.dumps({"stop": "x" * 3000}),
                               json.dumps(dict(edit, references=["unseen"])), raw, '{"stop":"blocked"}']):
        agent = Session(Scripted(reply), "loopback-lmstudio-v1", api.LMSTUDIO_PROMPT)
        result = ask(agent, shown, _budget("native")[0])
        assert dict(result.usage) == {"tokens": len(reply)}
        if i < 10:
            assert result.outcome == "FAILED" and result.state == "failed"
            assert not result.decision and not agent.recording
        else:
            assert result.decision and result.decision.kind == ("edit" if i == 10 else "stop")
    assert api.LMSTUDIO_ROUTE == "loopback-lmstudio-v1"
    assert "delta_bounds" in api.LMSTUDIO_PROMPT and "endpoint_constraints" in api.LMSTUDIO_PROMPT


def test_studio_schema_uses_only_public_bounds_and_keeps_stop() -> None:
    from rsi_eda.actor import session as api
    from rsi_eda.actor.model_service import lmstudio_payload

    view = {"mode": "wide", "targets": ["R@P"], "max_delta": 3,
            "objects": [{"role": "rail", "actions": ["translate_x"], "protected": False}],
            "endpoint_constraints": {"status": "known", "delta_bounds": {
                "rail": {"translate_x": [-2, 1]}}}}
    payload = lmstudio_payload(api.LMSTUDIO_PROMPT, json.dumps(view), 512)
    schema = cast(dict[str, Any], payload["response_format"])["json_schema"]["schema"]
    edit, stop = schema["anyOf"]
    assert stop["required"] == ["stop"] and stop["additionalProperties"] is False
    assert set(edit["properties"]["program"]["enum"]) == {
        f"edit('rail', 'translate_x', {n})\nverify()" for n in (-2, -1, 1)}
    assert edit["properties"]["edit"]["properties"]["target"]["enum"] == ["R@P"]
    view["endpoint_constraints"] = {"status": "unknown", "delta_bounds": {}}
    payload = lmstudio_payload(api.LMSTUDIO_PROMPT, json.dumps(view), 512)
    assert cast(dict[str, Any], payload["response_format"])["json_schema"]["schema"] == stop


def test_studio_opening_direction_keeps_magnitude_choice_and_stop() -> None:
    from rsi_eda.actor import session as api
    from rsi_eda.actor.model_service import lmstudio_payload

    objects = [{"role": name, "protected": False, "source": name,
                "points": [[x, 1], [x+10, 1], [x+10, 6], [x, 6]],
                "actions": ["translate_x", "move_edge"]} for name, x in (("lo", 0), ("hi", 13))]
    bound = {"translate_x": [-5, 5], "move_left": [-5, 5], "move_right": [-5, 5]}
    shown = json.dumps({
        "mode": "wide", "targets": ["R@pair"], "objects": objects, "max_delta": 5,
        "endpoint_constraints": {"status": "known", "delta_bounds": {"lo": bound, "hi": bound}},
        "target_edge_facts": [{"target": "R@pair", "x_spacing_dbu": {
            "left_x": 10, "right_x": 13, "left_role": "lo", "right_role": "hi", "measured": 3,
            "minimum": 6}}]})
    payload = lmstudio_payload(api.LMSTUDIO_PROMPT, shown, 512)
    schema = cast(dict[str, Any], payload["response_format"])["json_schema"]["schema"]
    left, right, stop = schema["anyOf"]
    assert stop["required"] == ["stop"]
    for branch, role, side, sign in ((left, "lo", "move_right", -1), (right, "hi", "move_left", 1)):
        # Keep insufficient, exact and excessive steps. Never choose a solution.
        assert set(branch["properties"]["program"]["enum"]) == {
            f"edit({role!r}, {action!r}, {sign * d})\nverify()"
            for action in (side, "translate_x") for d in range(1, 6)}
        assert branch["properties"]["submit"] == {"type": "boolean"}
    closing = json.dumps({"program": "edit('lo', 'translate_x', 1)\nverify()",
                          "edit": {"target": "R@pair", "checkpoint": "gap 3",
                                   "parameters": {"lo.delta": "step"}, "expected": "change",
                                   "recheck": ["gap"]}, "references": [], "submit": False})
    decision = ask(Session(Scripted(closing), api.LMSTUDIO_ROUTE, api.LMSTUDIO_PROMPT),
                   shown, _budget("closing")[0])
    assert decision.outcome == "FAILED" and decision.usage["tokens"] == len(closing)


def _v7_transfer_view() -> dict[str, Any]:
    """The v7 transfer gap: a protected six-point wall left, a pad rectangle right."""
    target = "LOCAL.S.1@[((12, 0), (12, 12)), ((17, 0), (17, 12))]"
    bounds = {"move_left": [-10, 10], "move_right": [-10, 10]}
    return {
        "mode": "wide", "targets": [target], "max_delta": 10,
        "objects": [
            {"role": "wall", "protected": True, "source": "wall",
             "points": [[0, 0], [12, 0], [12, 4], [8, 4], [8, 12], [0, 12]],
             "actions": []},
            {"role": "i0001_pad", "protected": False, "source": "i0001_pad",
             "points": [[17, 0], [27, 0], [27, 12], [17, 12]],
             "actions": ["move_edge"]},
        ],
        "endpoint_constraints": {"status": "known", "delta_bounds": {"i0001_pad": bounds}},
        "target_edge_facts": [{"target": target, "x_spacing_dbu": {
            "left_x": 12, "right_x": 17, "left_role": "wall", "right_role": "i0001_pad",
            "measured": 5, "minimum": 8}}],
    }


def test_studio_opening_direction_uses_only_the_edited_rectangular_edge() -> None:
    from rsi_eda.actor import session as api
    from rsi_eda.actor.model_service import lmstudio_payload

    view = _v7_transfer_view()
    assert api._opening_direction(view, "i0001_pad", "move_left") == 1
    assert api._opening_direction(view, "i0001_pad", "move_right") == 0
    assert api._opening_direction(view, "i0001_pad", "translate_x") == 1
    assert api._opening_direction(view, "wall", "translate_x") is None
    shown = json.dumps(view)
    payload = lmstudio_payload(api.LMSTUDIO_PROMPT, shown, 512)
    schema = cast(dict[str, Any], payload["response_format"])["json_schema"]["schema"]
    branch, stop = schema["anyOf"]
    assert stop["required"] == ["stop"]
    programs = set(branch["properties"]["program"]["enum"])
    # Only the opening direction remains: positive move_left steps 1..10, never -7.
    assert programs == {
        f"edit('i0001_pad', 'move_left', {d})\nverify()" for d in range(1, 11)}
    assert not any(re.search(r", -\d+\)", program) for program in programs)
    closing = json.dumps({
        "program": "edit('i0001_pad', 'move_left', -7)\nverify()",
        "edit": {"target": view["targets"][0], "checkpoint": "measured 5 < minimum 8",
                 "parameters": {"i0001_pad.delta": "-7"}, "expected": "gap 12",
                 "recheck": ["spacing", "endpoints"]}, "references": [], "submit": True})
    decision = ask(Session(Scripted(closing), api.LMSTUDIO_ROUTE, api.LMSTUDIO_PROMPT),
                   shown, _budget("closing")[0])
    assert decision.outcome == "FAILED" and decision.usage["tokens"] == len(closing)


def test_studio_opening_direction_accepts_rectangular_left_when_right_is_polygon() -> None:
    from rsi_eda.actor import session as api

    view = _v7_transfer_view()
    view["objects"][0] = {"role": "wall", "protected": False, "source": "wall",
                          "points": [[0, 0], [10, 0], [10, 12], [0, 12]],
                          "actions": ["translate_x", "move_edge"]}
    view["objects"][1]["points"] = [[17, 0], [27, 0], [27, 4], [22, 4], [22, 12], [17, 12]]
    gap = view["target_edge_facts"][0]["x_spacing_dbu"]
    gap["left_x"], gap["right_x"] = 10, 17
    assert api._opening_direction(view, "wall", "translate_x") == -1
    assert api._opening_direction(view, "wall", "move_right") == -1
    assert api._opening_direction(view, "wall", "move_left") == 0
    assert api._opening_direction(view, "i0001_pad", "translate_x") is None
    assert api._opening_direction(view, "i0001_pad", "move_left") is None


def test_studio_opening_direction_keeps_rectangular_pair_semantics() -> None:
    from rsi_eda.actor import session as api

    view = _v7_transfer_view()
    view["objects"][0] = {"role": "wall", "protected": False, "source": "wall",
                          "points": [[0, 0], [12, 0], [12, 12], [0, 12]],
                          "actions": ["translate_x", "move_edge"]}
    assert api._opening_direction(view, "wall", "translate_x") == -1
    assert api._opening_direction(view, "wall", "move_right") == -1
    assert api._opening_direction(view, "wall", "move_left") == 0
    assert api._opening_direction(view, "i0001_pad", "translate_x") == 1
    assert api._opening_direction(view, "i0001_pad", "move_left") == 1
    assert api._opening_direction(view, "i0001_pad", "move_right") == 0


def test_studio_opening_direction_rejects_unbound_or_invalid_edited_role() -> None:
    from copy import deepcopy

    from rsi_eda.actor import session as api

    base = _v7_transfer_view()

    def variant(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        view = deepcopy(base)
        change(view)
        return view

    bad = [
        variant(lambda v: v["objects"][1].__setitem__(
            "points", [[17, 0], [27, 0], [27, 12]])),
        variant(lambda v: v["objects"][1].__setitem__(
            "points", [[17, 0], [27, 0], [27, 12], [17, 12], [22, 6]])),
        variant(lambda v: v["objects"][1].__setitem__(
            "points", [[18, 0], [27, 0], [27, 12], [18, 12]])),
        variant(lambda v: v["target_edge_facts"][0].pop("x_spacing_dbu")),
        variant(lambda v: v["target_edge_facts"].append(dict(v["target_edge_facts"][0]))),
        variant(lambda v: v.__setitem__("targets", ["other"])),
        variant(lambda v: v["objects"][1].__setitem__("source", "wall")),
    ]
    for view in bad:
        assert api._opening_direction(view, "i0001_pad", "move_left") is None
    off_edge_left = variant(lambda v: v["objects"][0].__setitem__(
        "points", [[0, 0], [11, 0], [11, 12], [0, 12]]))
    assert api._opening_direction(off_edge_left, "wall", "translate_x") is None
    assert api._opening_direction(off_edge_left, "i0001_pad", "move_left") == 1
    assert api._opening_direction(base, "stranger", "translate_x") is None
