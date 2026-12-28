"""Formal W-arm joint launch: DeepSeek Explore answers one JSON object."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.actor.model_service import DeepSeekApproval
from rsi_eda.actor.session import Service
from rsi_eda.wide.admission import AdmissionTrace, Slot, admit_slot, verify_trace
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.explore import Audit, Registry
from rsi_eda.wide.formal_explore import propose_cells_formal
from rsi_eda.wide.prefix import Prefix
from rsi_eda.wide.run import close_physical, inventory_of, launch_joint, restore_joint
from rsi_eda.wide.workers import (
    DeepSeekActor, TaskArchive, WorkerAccounts, _lock, _query, connections_by_task,
    run_deepseek, visible_task,
)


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
                       accounts: WorkerAccounts) -> tuple[AdmissionTrace, AdmissionTrace]:
    """Admit the two W10 slots of a joint plan in registered order, then verify.

    Each slot is admitted against its own W10 task ledger (``accounts.tasks``),
    the exact ledger ``run_deepseek`` later requires on the ready trace. The
    mechanism slot is admitted against an empty history; the transfer slot
    against that one trace (it may be revised once). Both traces are verified
    before any DeepSeek request is built from their admissions.
    """
    if accounts.plan != plan or len(accounts.tasks) != 2:
        raise ValueError("worker accounts do not match the joint plan")
    start = admit_slot(first, (), plan, accounts.tasks[0])
    verify_trace(start)
    revised = admit_slot(second, (start,), plan, accounts.tasks[1])
    verify_trace(revised)
    return start, revised


def formal_wide_approvals(plan: BatchPlan, traces: tuple[AdmissionTrace, ...],
                          actor: DeepSeekActor, manifest: str) -> tuple[tuple[str, DeepSeekApproval], ...]:
    """Pre-compute each ready task's exact DeepSeek request before dispatch.

    Mirrors ``workers._prepare_external``: the locked snapshot and the task's
    admission focus give the exact visible request, and both signers share the
    one registered ``manifest`` digest.  Tasks that are not ready get none.
    """
    if type(manifest) is not str or not re.fullmatch("[0-9a-f]{64}", manifest):
        raise ValueError("invalid approval manifest")
    locked = _lock(plan, actor)
    connections = connections_by_task(plan, actor.connections)
    approvals: list[tuple[str, DeepSeekApproval]] = []
    for trace in traces:
        ready = trace.ready
        if not ready:
            continue
        task = trace.slot.pick.seed.task_id
        focus = _query(ready, locked)
        connection = connections.get(task)
        shown = visible_task(trace.slot, ready.parent, focus.result, locked,
                             connection=connection)
        request = actor.route.request(shown)
        request.check_wide_secrets((actor.secret,), external=True)
        approvals.append((task, DeepSeekApproval(manifest, manifest, manifest, request.digest)))
    return tuple(approvals)


def dispatch_formal_wide(plan: BatchPlan, traces: tuple[AdmissionTrace, ...],
                         actor: DeepSeekActor,
                         approvals: tuple[tuple[str, DeepSeekApproval], ...],
                         workers: int = 2) -> tuple[TaskArchive, ...]:
    """Run the DeepSeek Wide workers under the pre-computed approvals.

    ``run_deepseek`` still checks that the approvals cover exactly the ready
    tasks and that each request matches its approval before anything is sent.
    """
    return run_deepseek(plan, traces, replace(actor, approvals=approvals), workers)


def dispatch_formal_joint(plan: BatchPlan, first: Slot, second: Slot, actor: DeepSeekActor,
                          root: Path, manifest: str, output: Path, *,
                          workers: int = 2,
                          completed: Callable[[tuple[TaskArchive, ...]], None] | None = None) -> Prefix:
    """Run one formal W joint dispatch: admit, call DeepSeek, seal and restore.

    ``admit_formal_slots`` books both W09 admissions against the actor's own
    W10 task ledgers, ``formal_wide_approvals`` derives the per-request
    approvals under ``manifest``, ``dispatch_formal_wide`` sends the DeepSeek
    calls, the optional ``completed`` callback records the returned archives
    as the root's completion/audit originals, and ``close_formal_wide`` seals
    the joint root and restores the index-pinned prefix.
    """
    traces = admit_formal_slots(plan, first, second, actor.accounts)
    approvals = formal_wide_approvals(plan, traces, actor, manifest)
    archives = dispatch_formal_wide(plan, traces, actor, approvals, workers)
    if completed is not None:
        completed(archives)
    return close_formal_wide(plan, root, manifest, output)


def close_formal_wide(plan: BatchPlan, root: Path, manifest: str, output: Path) -> Prefix:
    """Close the workers' joint root into a sealed next prefix and restore it.

    ``close_physical`` re-reads both physical task archives against the
    registered manifest and writes ``index.json``; the pin is that index's own
    digest, and ``restore_joint`` must restore the same sealed prefix.
    """
    replay = close_physical(plan, root, inventory_of(root), output, manifest=manifest)
    index = replay.prefix.ref.parent / "index.json"
    restored = restore_joint(index, sha256(index.read_bytes()).hexdigest())
    if restored != replay.prefix:
        raise ValueError("restored prefix differs from the sealed one")
    return restored
