import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.actor.session import Answer, ApiBudget, Frozen, Request
from rsi_eda.runtime.budget import Charge, Ledger
from rsi_eda.wide.catalog import register_template
from rsi_eda.wide.explore import (
    Audit, Cell, Context, Fact, Option, Registry, propose_cells,
)
from .test_catalog import POLICY, SOURCE, TEMPLATE

RAW = ' [ {"rule":"S.1","relation":"corner","restriction":"one_side"} ] '
CELL = Cell("S.1", "corner", "one_side")


class Recorded:
    def __init__(self, raw: str = RAW) -> None:
        self.shown: list[str] = []
        self.raw = raw

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        self.shown.append(request.messages[-1].content)
        return lambda: Answer(raw=self.raw, usage={"tokens": 15})


def fixture(path: Path) -> tuple[Context, Registry, Audit]:
    template = register_template(TEMPLATE, SOURCE, POLICY)
    option = Option("S.1", "one_side", template)
    facts = tuple(Fact("development", kind, "approved " + kind)
                  for kind in ("coverage", "interaction", "feedback", "experience"))
    context = Context("c" * 64, facts, (("slots", 3),))
    registry = Registry((option,), POLICY, (), context)
    budget = ApiBudget(Ledger("batch", {"api": 1}, api_timeout=5, seconds=10),
                       Charge("api", "run", "explore", 0, 0, "ask-1", "explore", batch_id="b"))
    audit = Audit(Frozen(route="controlled", parameters={}, prompt="Propose cells."), budget, path)
    return context, registry, audit


def test_wide_relation_pending(tmp_path: Path) -> None:
    context, registry, audit = fixture(tmp_path / "ask.json")
    model = Recorded()
    result = propose_cells(context, model, registry, audit)
    assert not result.approved and result.pending == (CELL,)
    assert all(f.text in model.shown[0] for f in context.facts)
    assert "one_side" in model.shown[0] and "shared_via" in model.shown[0]
    assert audit.budget.ledger.balance("api").charged == 1
    raw = json.loads(audit.path.read_bytes())
    assert raw["response"] == RAW and raw["usage"] == {"tokens": 15}
    approved = replace(registry, registered=(CELL,))
    ready = propose_cells(context, None, approved, replace(audit, replay_sha256=result.archive))
    assert ready.approved == (CELL,) and ready.approved[0].cell_id == CELL.cell_id
    assert ready.archive == result.archive and ready.pending == ()
    assert replace(CELL, restriction="other").cell_id != CELL.cell_id


def test_wide_context_isolation(tmp_path: Path) -> None:
    context, registry, audit = fixture(tmp_path / "ask.json")
    model = Recorded()
    for fact in (Fact("evaluation", "feedback", "private"),
                 Fact("development", "patch", "raw patch"),
                 Fact("acceptance", "experience", "private")):
        dirty = replace(context, facts=context.facts + (fact,))
        with pytest.raises(ValueError, match="context"):
            propose_cells(dirty, model, replace(registry, frozen=dirty), audit)
    with pytest.raises(ValueError, match="context"):
        propose_cells(replace(context, facts=(Fact("development", "feedback", "changed"),)),
                      model, registry, audit)
    assert not model.shown and not audit.budget.ledger.events and not audit.path.exists()
    original = propose_cells(context, model, registry, audit)
    replay = replace(audit, replay_sha256=original.archive)
    assert propose_cells(context, model, registry, replay) == original
    assert len(model.shown) == 1 and audit.budget.ledger.balance("api").completed == 1
    with pytest.raises(ValueError, match="archive"):
        propose_cells(context, None, registry, replace(replay, replay_sha256="0" * 64))


@pytest.mark.parametrize("raw", [
    '[{"rule":"S.1","relation":"x","restriction":"one_side","quota":10}]',
    '[{"rule":"S.2","relation":"x","restriction":"one_side"}]',
    '[{"rule":"S.1","relation":"x","restriction":"all"}]',
])
def test_model_cannot_register_or_set_quota(tmp_path: Path, raw: str) -> None:
    context, registry, audit = fixture(tmp_path / "request.json")
    with pytest.raises(ValueError):
        propose_cells(context, Recorded(raw), registry, audit)
    assert json.loads(audit.path.read_bytes())["response"] == raw
    assert audit.budget.ledger.balance("api").charged == 1
    assert context.budget == (("slots", 3),) and not registry.registered


def test_failed_request_cannot_replay(tmp_path: Path) -> None:
    from hashlib import sha256

    class InvalidCost:
        def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
            return lambda: Answer(raw=RAW, usage={"tokens": -1})

    context, registry, audit = fixture(tmp_path / "failed.json")
    with pytest.raises(ValueError, match="usage"):
        propose_cells(context, InvalidCost(), registry, audit)
    assert audit.budget.ledger.balance("api").failed == 1
    replay = replace(audit, replay_sha256=sha256(audit.path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="replay"):
        propose_cells(context, None, registry, replay)
