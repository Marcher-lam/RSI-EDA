"""DeepSeek formal Explore: one JSON object reply, W07's own cell validation."""
from __future__ import annotations

import json

from rsi_eda.actor.session import Service
from rsi_eda.wide.explore import (
    Audit, CellProposals, Context, Registry, _cell_proposals, _request, _response,
)


def propose_cells_formal(context: Context, model: Service | None, registry: Registry,
                         audit: Audit) -> CellProposals:
    """Ask the frozen DeepSeek Explore route for cells in one JSON object.

    The visible context, ledger booking, archive and replay are W07's own; the
    reply is ``{"cells": [...]}`` because the external route answers with a
    JSON object, and every cell is validated by the shared W07 check.
    """
    request = _request(context, registry, audit.frozen)
    raw, digest = _response(request, model, audit)
    body = json.loads(raw)
    if not isinstance(body, dict) or set(body) != {"cells"}:
        raise ValueError("expected Explore cell object")
    return _cell_proposals(body["cells"], registry, digest)
