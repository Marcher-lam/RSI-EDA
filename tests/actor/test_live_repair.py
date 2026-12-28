"""Live DeepSeek repair-loop actor: multi-turn sessions under a standing grant."""

import json
import socket
import time
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from rsi_eda.actor.model_service import (
    DeepSeekGrant,
    DeepSeekLiveService,
    DeepSeekRepairRoute,
    DeepSeekRoute,
)
from rsi_eda.actor.session import (
    DEEPSEEK_REPAIR_ROUTE,
    PROMPT,
    ApiBudget,
    Session,
    SessionActor,
    ask,
)
from rsi_eda.runtime.budget import Charge, Ledger

_GRANT = "a" * 64
_VISIBLE = json.dumps({
    "task": {"strategy": "target_strict", "targets": ["S.1@B@117"]},
    "now": {"parent": "b" * 64, "revision": None},
}, sort_keys=True)
_SECOND = json.dumps({
    "task": {"strategy": "target_strict", "targets": []},
    "now": {"parent": "b" * 64, "revision": 1},
    "last": {"program": "measure('spacing', [0, 18], [['A'], ['B']])"},
}, sort_keys=True)


def _charge(event: str) -> Charge:
    return Charge(
        resource="api", run_id="run-1", task_id="task-1", revision=1,
        attempt_id=1, event_id=event, purpose="repair",
    )


def _refuse_network(*args: object, **options: object) -> None:
    raise AssertionError("the network was touched")


@pytest.fixture
def chat_stub(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    import http.client

    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    monkeypatch.setattr(socket, "socket", _refuse_network)
    return stub


@pytest.fixture
def flash_stub(chat_stub: MagicMock, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    import http.client

    https = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", https)
    https.return_value.getresponse.return_value.status = 200
    return https


def _answered(stub: MagicMock, content: str, usage: dict[str, int] | None = None) -> None:
    counts = usage or dict(prompt_tokens=80, completion_tokens=12, total_tokens=92,
                           prompt_cache_hit_tokens=48, prompt_cache_miss_tokens=32)
    stub.return_value.getresponse.return_value.read.return_value = json.dumps({
        "model": "deepseek-flash", "usage": counts,
        "choices": [{"message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
    }).encode()


def test_repair_route_keeps_the_deepseek_options_under_the_repair_prompt() -> None:
    wide = DeepSeekRoute(max_tokens=384)
    repair = DeepSeekRepairRoute(max_tokens=384)
    assert isinstance(repair, DeepSeekRoute) and repair.model == wide.model == "deepseek-flash"
    frozen = repair.frozen
    assert frozen.route == DEEPSEEK_REPAIR_ROUTE != wide.frozen.route
    assert frozen.prompt == PROMPT and frozen.prompt != wide.frozen.prompt
    assert dict(frozen.parameters) == dict(wide.frozen.parameters)
    assert frozen.parameters["endpoint"] == "https://api.deepseek.com/chat/completions"
    assert frozen.digest != wide.frozen.digest


def test_live_service_multi_turn_session_keeps_history(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=512)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                  secret="fixture-key")
    session = service.session("run-1", "task-1")
    assert session.frozen.route == DEEPSEEK_REPAIR_ROUTE
    assert session.frozen.digest == route.frozen.digest
    actor = SessionActor(session)
    book = Ledger("task", {"api": 2}, seconds=30, api_timeout=10)
    _answered(flash_stub, '{"stop":"nothing measured yet"}')
    first = actor(_VISIBLE, ApiBudget(book, _charge("act-1")))
    assert first.outcome == "ANSWERED" and first.decision and first.decision.kind == "stop"
    _answered(flash_stub, '{"stop":"done"}')
    second = actor(_SECOND, ApiBudget(book, _charge("act-2")))
    assert second.outcome == "ANSWERED" and second.decision and second.decision.kind == "stop"
    assert first.request != second.request and first.request.frozen == second.request.frozen
    assert flash_stub.call_count == 2
    calls = flash_stub.return_value.request.call_args_list
    bodies = [json.loads(call.args[2]) for call in calls]
    assert [len(body["messages"]) for body in bodies] == [2, 4]
    assert bodies[1]["messages"][1] == {"role": "user", "content": _VISIBLE}
    assert bodies[1]["messages"][2]["role"] == "assistant"
    assert bodies[1]["messages"][3] == {"role": "user", "content": _SECOND}
    assert bodies[0]["messages"][0] == {"role": "system", "content": PROMPT}
    for body in bodies:
        assert body["model"] == "deepseek-flash" and body["stream"] is False
        assert body["thinking"] == {"type": "disabled"}
        assert body["response_format"] == {"type": "json_object"}
        assert body["max_tokens"] == 512
    assert [e.state for e in book.events] == [
        "reserved", "charged", "started", "completed"] * 2
    assert first.usage["prompt_cache_hit_tokens"] == 48
    assert second.usage["prompt_cache_miss_tokens"] == 32


def test_live_service_uses_the_larger_repair_input_ceiling(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=512)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                  secret="fixture-key")
    actor = SessionActor(service.session("run-1", "task-1"))
    book = Ledger("task", {"api": 2}, seconds=30, api_timeout=10)
    _answered(flash_stub, '{"stop":"done"}', dict(
        prompt_tokens=20_000, completion_tokens=4, total_tokens=20_004,
        prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=20_000))
    reply = actor(_VISIBLE, ApiBudget(book, _charge("act-1")))
    assert reply.outcome == "ANSWERED" and reply.decision and reply.decision.kind == "stop"
    _answered(flash_stub, '{"stop":"done"}', dict(
        prompt_tokens=131_073, completion_tokens=4, total_tokens=131_077,
        prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=131_073))
    refused = actor(_SECOND, ApiBudget(book, _charge("act-2")))
    assert refused.outcome == "FAILED" and "usage" in refused.reason


def test_live_service_keeps_the_gate_open_after_a_refused_answer(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=512)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                  secret="fixture-key")
    actor = SessionActor(service.session("run-1", "task-1"))
    book = Ledger("task", {"api": 3}, seconds=30, api_timeout=10)
    _answered(flash_stub, '{"program":"edit(id=\\"p1\\", side=\\"right\\", delta=5)\\nverify()"}')
    first = actor(_VISIBLE, ApiBudget(book, _charge("act-1")))
    assert first.outcome == "ANSWERED" and first.decision is not None
    assert first.decision.kind == "refused"
    _answered(flash_stub, '{"stop":"done"}')
    second = actor(_SECOND, ApiBudget(book, _charge("act-2")))
    assert second.outcome == "ANSWERED" and second.decision is not None
    assert second.decision.kind == "stop"


def test_live_service_binds_each_request_digest(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=256)
    grant = DeepSeekGrant(_GRANT, _GRANT, _GRANT)
    service = DeepSeekLiveService(route, grant, secret="fixture-key")
    session = service.session("run-1", "task-1")
    book = Ledger("task", {"api": 1}, seconds=30, api_timeout=10)
    _answered(flash_stub, '{"stop":"no"}')
    result = ask(session, _VISIBLE, ApiBudget(book, _charge("act-1")))
    assert result.outcome == "ANSWERED"
    # The request carries its own digest; another route's or another turn's
    # request is not this session's.
    other = DeepSeekRoute(max_tokens=256).request('{"mode":"wide","task_id":"task-1"}')
    assert other.digest != result.request.digest
    with pytest.raises(ValueError, match="unapproved DeepSeek request"):
        service.start_until(other, time.monotonic() + 5)
    assert flash_stub.call_count == 1
    wrong = replace(result.request, grammar='root ::= "{"')
    with pytest.raises(ValueError, match="unapproved DeepSeek request"):
        service.start_until(wrong, time.monotonic() + 5)
    assert flash_stub.call_count == 1


def test_live_service_requires_a_matching_grant() -> None:
    route = DeepSeekRepairRoute(max_tokens=256)
    for grant in (
        DeepSeekGrant(_GRANT, "b" * 64, _GRANT),
        DeepSeekGrant(_GRANT, _GRANT, "b" * 64),
        DeepSeekGrant("not-a-digest", "not-a-digest", "not-a-digest"),
    ):
        with pytest.raises(ValueError):
            DeepSeekLiveService(route, grant, secret="fixture-key")
    for secret in ("", " ", "bad\nheader"):
        with pytest.raises(ValueError):
            DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT), secret=secret)
    with pytest.raises(ValueError):
        DeepSeekLiveService(DeepSeekRoute(max_tokens=256),  # type: ignore[arg-type]
                            DeepSeekGrant(_GRANT, _GRANT, _GRANT), secret="fixture-key")


def test_live_service_rejects_repair_visible_of_another_shape(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=256)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                  secret="fixture-key")
    session = service.session("run-1", "task-1")
    book = Ledger("task", {"api": 1}, seconds=30, api_timeout=10)
    result = ask(session, '{"mode":"wide","task_id":"task-1"}', ApiBudget(book, _charge("act-1")))
    assert result.outcome == "FAILED" and "wrong DeepSeek task" in result.reason
    assert result.decision is None and not session.recording
    assert not flash_stub.called


def test_live_repair_refuses_an_escaped_secret(flash_stub: MagicMock) -> None:
    secret = "secret-0123"
    route = DeepSeekRepairRoute(max_tokens=256)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT), secret=secret)
    session = service.session("run-1", "task-1")
    shown = (r'{"now":{"parent":"' + "b" * 64 + r'","revision":null},'
             r'"task":{"strategy":"target_strict","targets":["G@\u0073ecret-0123"]}}')
    book = Ledger("task", {"api": 1}, seconds=30, api_timeout=10)
    with pytest.raises(ValueError, match="sensitive Wide request") as exc:
        ask(session, shown, ApiBudget(book, _charge("act-1")))
    assert secret not in str(exc.value)
    assert not flash_stub.called and not book.events


def test_live_service_failure_is_single_send(flash_stub: MagicMock) -> None:
    route = DeepSeekRepairRoute(max_tokens=256)
    service = DeepSeekLiveService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                  secret="fixture-key")
    session = service.session("run-1", "task-1")
    response = flash_stub.return_value.getresponse.return_value
    response.status = 503
    response.read.return_value = b'{"error":{"message":"busy"}}'
    book = Ledger("task", {"api": 2}, seconds=30, api_timeout=10)
    result = ask(session, _VISIBLE, ApiBudget(book, _charge("act-1")))
    assert result.outcome == "FAILED" and result.decision is None and not session.recording
    assert flash_stub.call_count == flash_stub.return_value.request.call_count == 1
    assert book.balance("api").charged == 1
    # The closed gate stops the following turn without calling the service.
    second = ask(session, _SECOND, ApiBudget(book, _charge("act-2")))
    assert second.outcome == "FAILED" and "DeepSeek connect failure" in second.reason
    assert flash_stub.call_count == 1


def test_session_actor_answers_through_ask() -> None:
    class Scripted:
        def __init__(self) -> None:
            self.asked = 0

        def start(self, request: object, timeout: float | None) -> object:
            self.asked += 1
            from rsi_eda.actor.session import Answer
            return lambda: Answer(raw='{"stop":"no evidence"}', usage={"prompt_tokens": 1})

    service = Scripted()
    session = Session(service, "frozen-model@v1")  # type: ignore[arg-type]
    actor = SessionActor(session)
    book = Ledger("task", {"api": 1})
    result = actor(_VISIBLE, ApiBudget(book, _charge("act-1")))
    assert result.outcome == "ANSWERED" and result.decision is not None
    assert service.asked == 1 and actor.session is session
