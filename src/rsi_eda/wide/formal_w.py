"""Formal W-arm joint launch: DeepSeek Explore answers one JSON object."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rsi_eda.actor.session import Service
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide.admission import AdmissionTrace, Slot, admit_slot, verify_trace
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.explore import Audit, Registry
from rsi_eda.wide.formal_explore import propose_cells_formal
from rsi_eda.wide.run import launch_joint


def launch_joint_formal(root: Path, manifest: str, base: BatchPlan, registry: Registry,
                        audit: Audit, service: Service,
                        dispatch: Callable[[BatchPlan], None]) -> None:
    """The registered W99 joint launch with the DeepSeek Explore reply decoding.

    Every approval, registration and plan check is ``wide.run.launch_joint``'s
    own; only the Explore reply is the formal ``{"cells": [...]}`` object.
    """
    launch_joint(root, manifest, base, registry, audit, service, dispatch,
                 propose=propose_cells_formal)


def admit_formal_slots(plan: BatchPlan, first: Slot, second: Slot,
                       ledger: Ledger) -> tuple[AdmissionTrace, AdmissionTrace]:
    """Admit the two W10 slots of a joint plan in registered order, then verify.

    The mechanism slot is admitted against an empty history; the transfer slot
    against that one trace (it may be revised once). Both traces are verified
    before any DeepSeek request is built from their admissions.
    """
    start = admit_slot(first, (), plan, ledger)
    verify_trace(start)
    revised = admit_slot(second, (start,), plan, ledger)
    verify_trace(revised)
    return start, revised
