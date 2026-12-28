"""DeepSeek formal Explore: a JSON object holding the W07 cell list."""
import json
import socket
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rsi_eda.actor.model_service import (
    DeepSeekExploreRoute,
    DeepSeekExploreService,
    DeepSeekGrant,
    DeepSeekRepairRoute,
)
from rsi_eda.wide.formal_explore import propose_cells_formal

from .test_explore import CELL, Recorded, fixture

_GRANT = "a" * 64
_OK = json.dumps({"cells": [{"rule": "S.1", "relation": "corner", "restriction": "one_side"}]})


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


def test_formal_explore_calls_deepseek_and_validates(tmp_path: Path, flash_stub: MagicMock) -> None:
    route = DeepSeekExploreRoute(max_tokens=256)
    context, registry, audit = fixture(tmp_path / "ask.json")
    audit = replace(audit, frozen=route.frozen)
    service = DeepSeekExploreService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT),
                                     secret="fixture-key")
    flash_stub.return_value.getresponse.return_value.read.return_value = json.dumps({
        "model": "deepseek-flash",
        "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440,
                  "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 300},
        "choices": [{"message": {"role": "assistant", "content": _OK}, "finish_reason": "stop"}],
    }).encode()
    result = propose_cells_formal(context, service, registry, audit)
    assert result.pending == (CELL,) and not result.approved
    assert audit.budget.ledger.balance("api").charged == 1
    stored = json.loads(audit.path.read_bytes())
    assert stored["response"] == _OK and stored["usage"]["completion_tokens"] == 40
    assert stored["usage"]["prompt_cache_hit_tokens"] == 100
    assert flash_stub.call_count == 1
    call = flash_stub.return_value.request.call_args
    assert call.args[:2] == ("POST", "/chat/completions")
    body = json.loads(call.args[2])
    assert body["model"] == "deepseek-flash" and body["stream"] is False
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0] == {"role": "system", "content": route.frozen.prompt}
    visible = json.loads(body["messages"][1]["content"])
    assert visible["mode"] == "wide" and visible["purpose"] == "explore"


@pytest.mark.parametrize("raw,message", [
    ('[{"rule":"S.1","relation":"corner","restriction":"one_side"}]', "expected Explore cell object"),
    ('{"cells":{"rule":"S.1"}}', "expected Explore cell list"),
    ('{"cells":[{"rule":"S.9","relation":"corner","restriction":"one_side"}]}',
     "unauthorized rule or restriction"),
    ('{"cells":[{"rule":"S.1","relation":"corner"}]}', "invalid cell proposal"),
])
def test_formal_explore_rejects_bad_reply(tmp_path: Path, raw: str, message: str) -> None:
    context, registry, audit = fixture(tmp_path / "ask.json")
    with pytest.raises(ValueError, match=message):
        propose_cells_formal(context, Recorded(raw), registry, audit)


def test_explore_service_requires_matching_route_and_grant() -> None:
    route = DeepSeekExploreRoute(max_tokens=256)
    with pytest.raises(ValueError):
        DeepSeekExploreService(DeepSeekRepairRoute(max_tokens=256),  # type: ignore[arg-type]
                               DeepSeekGrant(_GRANT, _GRANT, _GRANT), secret="fixture-key")
    for grant in (DeepSeekGrant(_GRANT, "b" * 64, _GRANT),
                  DeepSeekGrant(_GRANT, _GRANT, "b" * 64),
                  DeepSeekGrant("x", "x", "x")):
        with pytest.raises(ValueError):
            DeepSeekExploreService(route, grant, secret="fixture-key")
    for secret in ("", " ", "bad\nheader"):
        with pytest.raises(ValueError):
            DeepSeekExploreService(route, DeepSeekGrant(_GRANT, _GRANT, _GRANT), secret=secret)
