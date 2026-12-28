"""Formal E2 driver helpers: live DeepSeek repair sessions per attempt."""
import json
from hashlib import sha256
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rsi_eda.actor.model_service import DeepSeekGrant, DeepSeekLiveService, DeepSeekRepairRoute
from rsi_eda.actor.session import (
    DEEPSEEK_REPAIR_ROUTE, PROMPT, ApiBudget, SessionActor, ask,
)
from rsi_eda.evaluation.formal_e2 import formal_repair_actor, formal_repair_profile
from rsi_eda.runtime.budget import Charge, Ledger

_GRANT = "a" * 64
_VISIBLE = json.dumps({
    "task": {"strategy": "target_strict", "targets": ["S.1@B@117"]},
    "now": {"parent": "b" * 64, "revision": None},
}, sort_keys=True)


def test_formal_repair_profile_matches_a_live_session() -> None:
    route = DeepSeekRepairRoute(max_tokens=512)
    grant = DeepSeekGrant(_GRANT, _GRANT, _GRANT)
    profile = formal_repair_profile(route)
    session = DeepSeekLiveService(route, grant, secret="fixture-key").session("run-1", "task-1")
    assert profile["route"] == session.frozen.route == DEEPSEEK_REPAIR_ROUTE
    assert profile["prompt"] == sha256(session.frozen.prompt.encode()).hexdigest()
    assert session.frozen.prompt == PROMPT
    assert profile["actor_frozen"] == session.frozen.digest
    assert profile["route"] != "local"


def test_formal_repair_actor_binds_a_fresh_session_per_attempt() -> None:
    route = DeepSeekRepairRoute(max_tokens=512)
    grant = DeepSeekGrant(_GRANT, _GRANT, _GRANT)
    actor = formal_repair_actor(route, grant, "fixture-key")
    scope = SimpleNamespace(session="run-a", pair=SimpleNamespace(block="case"))
    first = actor(cast(Any, scope))
    second = actor(cast(Any, scope))
    assert isinstance(first, SessionActor) and isinstance(second, SessionActor)
    assert first.session is not second.session
    assert first.session.service is not second.session.service
    assert (first.session.frozen.digest == second.session.frozen.digest
            == formal_repair_profile(route)["actor_frozen"])
    # The repair loop books under (scope.session, scope.pair.block); a zero API
    # quota refuses before any send, and a foreign task is refused outright.
    ledger = Ledger("run-a", {"api": 0}, seconds=30)
    refused = ask(first.session, _VISIBLE,
                  ApiBudget(ledger, Charge("api", "run-a", "case", 1, 1, "repair", "repair")))
    assert refused.outcome == "NOT_BOOKED"
    assert [event.state for event in ledger.events] == ["denied"]
    other = ApiBudget(ledger, Charge("api", "run-b", "case", 1, 1, "repair", "repair"))
    with pytest.raises(ValueError, match="this session asks for task"):
        ask(first.session, _VISIBLE, other)
    bad = formal_repair_actor(route, DeepSeekGrant(_GRANT, _GRANT, "b" * 64), "fixture-key")
    with pytest.raises(ValueError, match="invalid DeepSeek grant"):
        bad(cast(Any, scope))
