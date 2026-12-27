"""The LM Studio text completion protocol, tested without starting or reaching a server."""
import http.client
import json
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from rsi_eda.actor import model_service as service
from rsi_eda.actor import session


_MODEL = "qwen3.5-9b-mlx"
_VISIBLE = '{"mode":"wide","task_id":"task-1","label":"边"}'
_CONTENT = '{"stop":"missing measurement"}'
_CHOICE = {"index": 0, "text": _CONTENT, "logprobs": None, "finish_reason": "stop"}
_USAGE = {"prompt_tokens": 25, "completion_tokens": 16, "total_tokens": 41}


def _route() -> service.LocalRoute:
    return service.LocalRoute(_MODEL, "a" * 64, "b" * 64, 1234, 512, None, protocol="lmstudio")


def _approval(request: session.Request) -> service.Approval:
    return service.Approval("c" * 64, "c" * 64, "c" * 64, request.digest)


def _response(**changes: object) -> bytes:
    return json.dumps({"model": _MODEL, "object": "text_completion",
                       "id": "test-1", "created": 1, "stats": {},
                       "choices": [_CHOICE], "usage": _USAGE, **changes}).encode()


@pytest.fixture
def connection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    factory = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", factory)
    monkeypatch.setattr(http.client, "HTTPSConnection", MagicMock(side_effect=AssertionError))
    response = factory.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = _response()
    response.length = len(_response())
    response.headers.get_all.side_effect = lambda name, _: (
        [str(response.length)] if name == "Content-Length" else [])

    def read(size: int) -> bytes:
        body = bytes(response.read.return_value)
        response.length -= len(body)
        return body

    response.read.side_effect = read
    return factory


def test_native_identity_keeps_existing_route_frozen() -> None:
    old = service.LocalRoute("fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    expected = session.Frozen(route=session.WIDE_ROUTE, prompt=session.WIDE_PROMPT, parameters={
        "grammar_rules": session.WIDE_GBNF, "model": "fixture", "weights_sha256": "a" * 64,
        "server_sha256": "b" * 64, "port": 18082, "max_tokens": 512, "seed": 19,
        "temperature": 0, "stream": False, "retention": "local-only",
    })
    assert old.frozen == expected and old.request(_VISIBLE).grammar
    route = _route()
    assert route.frozen.route == session.LMSTUDIO_ROUTE
    assert route.frozen.prompt == session.LMSTUDIO_PROMPT
    assert route.frozen.parameters["endpoint"] == "http://127.0.0.1:1234/v1/completions"
    assert route.frozen.parameters["max_tokens"] == 512
    assert "store" not in route.frozen.parameters
    assert {"seed", "grammar_rules", "reasoning"}.isdisjoint(route.frozen.parameters)
    assert route.request(_VISIBLE).grammar is None
    assert route.request(_VISIBLE).digest != replace(route, max_tokens=256).request(_VISIBLE).digest
    for changes in (dict(port=1235), dict(model="other"), dict(seed=0), dict(protocol="unknown"),
                    dict(max_tokens=True), dict(max_tokens=4097), dict(weights_sha256="")):
        with pytest.raises(ValueError):
            replace(route, **changes)
    with pytest.raises(ValueError):
        replace(old, seed=None)


def test_one_native_post_matches_preflight_bytes(connection: MagicMock) -> None:
    route = _route()
    request = route.request(_VISIBLE)
    transport = service.LocalService(route, _approval(request))
    transport.session("run-1", "task-1")
    wait = transport.start(request, 5)
    assert transport.started and connection.call_args.args == ("127.0.0.1", 1234)
    prompt = (f"<|im_start|>system\n{session.LMSTUDIO_PROMPT}<|im_end|>\n"
              f"<|im_start|>user\n{_VISIBLE}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert service.lmstudio_prompt(session.LMSTUDIO_PROMPT, _VISIBLE) == prompt
    expected = {"model": _MODEL, "temperature": 0, "max_tokens": 512, "stream": False,
                "prompt": prompt, "stop": ["<|im_end|>"]}
    payload = service.lmstudio_payload(session.LMSTUDIO_PROMPT, _VISIBLE, 512)
    assert payload == expected
    body = service.lmstudio_body(session.LMSTUDIO_PROMPT, _VISIBLE, 512)
    assert body == json.dumps(expected, ensure_ascii=False, allow_nan=False).encode()
    conn = connection.return_value
    assert conn.auto_open == 0
    conn.request.assert_called_once_with("POST", "/v1/completions", body,
                                         headers={"Content-Type": "application/json"})
    answer = wait()
    assert answer.raw == transport.received == _CONTENT
    assert answer.usage == transport.usage == _USAGE
    assert transport.receipt and transport.receipt.usage_known and transport.receipt.stage == "complete"
    with pytest.raises(ValueError, match="consumed"):
        wait()
    with pytest.raises(ValueError, match="consumed"):
        transport.start(request, 5)
    assert connection.call_count == conn.request.call_count == conn.close.call_count == 1


def test_reject_credentials_drift_history_and_wrong_task_before_connect(connection: MagicMock) -> None:
    route = _route()
    original = route.request(_VISIBLE)
    approval = _approval(original)
    with pytest.raises(ValueError):
        service.LocalService(route, approval, secret="forbidden")
    history = session.Message(role="assistant", content="earlier reply")
    for request, task, proof in [
        (replace(original, grammar="unsupported"), "task-1", approval),
        (replace(original, messages=(*original.messages[:-1], history, original.messages[-1])), "task-1", approval),
        (original, "task-2", approval),
        (original, "task-1", replace(approval, user="d" * 64)),
        (original, "task-1", replace(approval, s0="d" * 64)),
        (original, "task-1", replace(approval, request_digest="d" * 64)),
    ]:
        transport = service.LocalService(route, proof)
        transport.session("run-1", task)
        with pytest.raises(ValueError):
            transport.start(request, 5)
        assert not transport.started
    connection.assert_not_called()


def test_requested_wide_format_matches_preflight(connection: MagicMock) -> None:
    route = _route()
    shown = json.dumps({**json.loads(_VISIBLE), "endpoint_constraints": {"status": "unknown"},
                        "targets": [], "objects": []})
    request = route.request(shown)
    transport = service.LocalService(route, _approval(request))
    transport.session("run-1", "task-1")
    assert transport.start(request, 5)().raw == _CONTENT
    body = connection.return_value.request.call_args.args[2]
    assert body == service.lmstudio_body(session.LMSTUDIO_PROMPT, shown, 512)
    schema = session.lmstudio_format(session.LMSTUDIO_PROMPT, shown)
    assert schema and json.loads(body)["response_format"] == schema
    assert route.frozen.parameters["response_policy"] == "wide-edit-or-stop-v1"
    assert "response_format" not in service.lmstudio_payload("Explore", shown, 256)


def test_explore_uses_same_text_completion_contract() -> None:
    assert service.lmstudio_payload("explore", "visible", 256)["max_tokens"] == 256
    raw = _response(choices=[dict(_CHOICE, text="[]")])
    assert service.parse_lmstudio(raw, 256) == session.Answer(raw="[]", usage=_USAGE)
    for cap in (0, False, 4097):
        with pytest.raises(ValueError):
            service.lmstudio_payload("explore", "visible", cap)
    with pytest.raises(ValueError):
        service.lmstudio_payload("", "visible", 256)


@pytest.mark.parametrize("control", ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                                     "<tool_call>", "<tool_response>"])
def test_no_prompt_control_injection(control: str) -> None:
    with pytest.raises(ValueError):
        service.lmstudio_prompt("safe", "task" + control)
    with pytest.raises(ValueError):
        service.lmstudio_body(control + "system", "task", 512)


@pytest.mark.parametrize("changes", [
    dict(model="wrong-model"),
    dict(object="chat.completion"),
    dict(error={"message": "refused"}),
    dict(output=[{"type": "message", "content": _CONTENT}]),
    dict(choices=[]),
    dict(choices=[_CHOICE, _CHOICE]),
    dict(choices=[dict(_CHOICE, index=1)]),
    dict(choices=[dict(_CHOICE, index=False)]),
    dict(choices=[dict(_CHOICE, logprobs={})]),
    dict(choices=[dict(_CHOICE, finish_reason="length")]),
    dict(choices=[dict(_CHOICE, finish_reason=None)]),
    dict(choices=[dict(_CHOICE, tool_calls=[{}])]),
    dict(choices=[dict(_CHOICE, refusal="refused")]),
    dict(choices=[dict(_CHOICE, message={"role": "assistant", "content": _CONTENT})]),
    dict(choices=[dict(_CHOICE, text=None)]),
    dict(choices=[dict(_CHOICE, text="")]),
    dict(choices=[dict(_CHOICE, text="not JSON")]),
    dict(choices=[dict(_CHOICE, text="<think>hidden</think>" + _CONTENT)]),
    dict(choices=[dict(_CHOICE, text='{"stop":"ok","stop":"conflict"}')]),
    dict(choices=[dict(_CHOICE, text='{"stop":NaN}')]),
])
def test_bad_reply_keeps_cost_but_never_reasoning(changes: dict[str, object]) -> None:
    with pytest.raises(session.RejectedAnswer) as failed:
        service.parse_lmstudio(_response(**changes), 512)
    assert failed.value.usage == _USAGE
    assert "hidden" not in str(failed.value)


@pytest.mark.parametrize("usage", [
    None, {}, {"prompt_tokens": 25}, {"completion_tokens": 16}, dict(_USAGE, total_tokens=42),
    dict(_USAGE, prompt_tokens=-1), dict(_USAGE, completion_tokens=True), dict(_USAGE, prompt_tokens=25.0),
])
def test_unverifiable_counts_are_unknown(usage: object) -> None:
    with pytest.raises(session.RejectedAnswer) as failed:
        service.parse_lmstudio(_response(usage=usage), 512)
    assert not failed.value.usage


@pytest.mark.parametrize("raw", [b"{", b"[]", b"null", b'{"usage":{},"usage":{}}', b"\xff"])
def test_unreadable_envelope_is_rejected(raw: bytes) -> None:
    with pytest.raises(session.RejectedAnswer) as failed:
        service.parse_lmstudio(raw, 512)
    assert not failed.value.usage


@pytest.mark.parametrize(("prompt", "generated"), [(25, 513), (7681, 16), (25, 0)])
def test_output_and_context_limits_preserve_charges(prompt: int, generated: int) -> None:
    usage = dict(prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt+generated)
    with pytest.raises(session.RejectedAnswer) as failed:
        service.parse_lmstudio(_response(usage=usage), 512)
    assert failed.value.usage == usage


def test_explicit_stop_at_limit_and_no_chat_fallback() -> None:
    usage = dict(prompt_tokens=7680, completion_tokens=512, total_tokens=8192)
    assert service.parse_lmstudio(_response(usage=usage), 512).usage == usage
    old = dict(model_instance_id=_MODEL, output=[dict(type="message", content=_CONTENT)],
               stats=dict(input_tokens=25, total_output_tokens=16))
    with pytest.raises(session.RejectedAnswer) as failed:
        service.parse_lmstudio(json.dumps(old).encode(), 512)
    assert not failed.value.usage


@pytest.mark.parametrize(("status", "body", "stage", "known"), [
    (200, _response(choices=[dict(_CHOICE, finish_reason="length")]), "protocol", True),
    (200, _response(choices=[dict(_CHOICE, text="[]")]), "protocol", True),
    (200, _response(usage=None), "usage", False),
    (200, _response(usage=dict(prompt_tokens=25, completion_tokens=513, total_tokens=538)), "usage", True),
    (200, b"invalid JSON", "protocol", False),
    (400, _response(error={"message": "refused"}), "http", True),
    (307, b"", "http", False),
])
def test_service_failures_do_not_retry(connection: MagicMock, status: int, body: bytes,
                                        stage: str, known: bool) -> None:
    conn = connection.return_value
    response = conn.getresponse.return_value
    response.status, response.read.return_value = status, body
    response.length = len(body)
    request = _route().request(_VISIBLE)
    transport = service.LocalService(_route(), _approval(request))
    transport.session("run-1", "task-1")
    with pytest.raises(session.RejectedAnswer) as failed:
        transport.start(request, 5)()
    assert transport.receipt and transport.receipt.stage == stage
    assert transport.receipt.usage_known is known
    assert failed.value.usage == transport.usage
    assert bool(transport.usage) is known and transport.received is None
    assert conn.request.call_count == connection.call_count == 1
    response.close.assert_called_once()
    conn.close.assert_called_once()


def test_usage_only_for_unsuccessful_or_late_replies() -> None:
    assert service.lmstudio_usage(_response(error="refusal")) == _USAGE
    assert service.lmstudio_usage(_response(usage=None)) == {}
    assert service.lmstudio_usage(b"truncated") == {}


@pytest.mark.parametrize("fault", ["oversized", "short", "late"])
def test_bounded_reads_and_late_usage(
    connection: MagicMock, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    clock = MagicMock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(service, "time", clock)
    response = connection.return_value.getresponse.return_value
    raw = _response()
    if fault == "oversized":
        raw = raw.ljust(262145, b" ")
    response.length = len(raw) + int(fault == "short")

    def read(size: int) -> bytes:
        assert size == min(len(raw) + int(fault == "short"), 262145)
        response.length -= len(raw)
        if fault == "late":
            clock.monotonic.return_value = 6.0
        return raw

    response.read.side_effect = read
    request = _route().request(_VISIBLE)
    transport = service.LocalService(_route(), _approval(request))
    transport.session("run-1", "task-1")
    with pytest.raises(session.LateAnswer if fault == "late" else session.RejectedAnswer) as rejected:
        transport.start(request, 5)()
    assert transport.receipt and transport.receipt.timed_out is (fault == "late")
    assert isinstance(rejected.value, (session.LateAnswer, session.RejectedAnswer))
    assert rejected.value.usage == transport.usage == _USAGE
    assert connection.call_count == connection.return_value.request.call_count == 1
    response.close.assert_called_once()


@pytest.mark.parametrize("ambiguous", ["length", "mixed"])
def test_duplicate_framing_never_reaches_actor(connection: MagicMock, ambiguous: str) -> None:
    response = connection.return_value.getresponse.return_value
    raw = _response()
    response.length = len(raw)
    response.headers.get_all.side_effect = lambda k, _: (
        [str(len(raw)), "1"] if ambiguous == "length" and k == "Content-Length"
        else [str(len(raw))] if k == "Content-Length"
        else ["chunked"] if ambiguous == "mixed" else [])
    route = _route()
    request = route.request(_VISIBLE)
    transport = service.LocalService(route, _approval(request))
    transport.session("run-1", "task-1")
    with pytest.raises(session.RejectedAnswer):
        transport.start(request, 5)()
    assert transport.received is None and transport.receipt and not transport.receipt.usage_known
