from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.wide.allocation import Funds
from rsi_eda.wide.coverage import CoverageReport, summarize_batch
from rsi_eda.wide.feedback import Policy, WorkQueues, route_feedback
from rsi_eda.wide.settlement import BatchLedger, BatchSettlement, settle_batch
from rsi_eda.wide.stopping import StopPolicy, next_batch
from .test_coverage import archived, stage
from .test_settlement import world


def finished(root: Path, *, empty: bool = False) -> tuple[BatchSettlement, CoverageReport, WorkQueues]:
    plan, _, publisher = world(root, [])
    snapshot = publisher.request.snapshot_ref
    assert snapshot
    a, b = (p.seed.task_id for p in plan.selected)
    if empty:
        rows = tuple(archived(root, plan, i, (stage(t, 0, "UNVERIFIED", reason="timeout"),),
                              status="NOT_ADMITTED", snapshot_id=snapshot.snapshot_id)
                     for i, t in enumerate((a, b)))
    else:
        rows = (archived(root, plan, 0, (stage(a, 0),), status="SIMULATED_PASS",
                         snapshot_id=snapshot.snapshot_id, verdict=dict(task_complete=True)),
                archived(root, plan, 1, (stage(b, 0, "REJECTED", reason="wrong_site"), stage(b, 1)),
                         status="UNVERIFIED", error="timeout", snapshot_id=snapshot.snapshot_id))
    settlement = settle_batch(plan, rows, publisher, BatchLedger())
    report = summarize_batch(plan, rows)
    return settlement, report, route_feedback(report, (), Policy(1, 2))


REQUIRED = Funds(1, 1, 1, 1, 1, 1)


def test_wide_soft_overshoot(tmp_path: Path) -> None:
    settled, report, queues = finished(tmp_path)
    policy = StopPolicy(1, 3, 2, REQUIRED)
    done = next_batch(settled, report, queues, policy, REQUIRED)
    assert not done.open_next and done.reasons == ("soft_target",)
    assert (done.success, done.failed, done.unverified, done.overshoot) == (1, 0, 1, 1)
    assert done.closed == 2 and done.gain == 2 and done.remaining == REQUIRED
    with pytest.raises(ValueError, match="settlement"):
        next_batch(replace(settled, receipts=settled.receipts[:1]), report, queues, policy, REQUIRED)


def test_wide_hard_stop(tmp_path: Path) -> None:
    from rsi_eda.wide.stopping import Progress

    full = finished(tmp_path / "full")
    empty = finished(tmp_path / "empty", empty=True)
    policy = StopPolicy(10, 3, 2, REQUIRED)
    limit = next_batch(*full, replace(policy, max_batches=1), REQUIRED)
    assert not limit.open_next and limit.reasons == ("max_batches",)
    history = Progress(("previous",), (), 1)
    no_tasks = next_batch(*empty, policy, REQUIRED, history)
    assert no_tasks.reasons == ("empty_limit",) and no_tasks.closed == 0
    low = replace(REQUIRED, candidate=0)
    poor = next_batch(*full, policy, low)
    assert not poor.open_next and poor.reasons == ("resources",) and poor.remaining == low
    assert next_batch(*full, policy, REQUIRED, history).open_next
    with pytest.raises(ValueError, match="already"):
        next_batch(*full, policy, REQUIRED, limit.history)


def test_independent_checks_and_suggestion(tmp_path: Path) -> None:
    from rsi_eda.wide.stopping import Progress

    full = finished(tmp_path)
    policy = StopPolicy(2, 5, 2, REQUIRED, min_independent=1, finish_when_stable=True)
    old = Progress(("prior",), (("prior", "w-000001", "failed"),))
    decide = next_batch(*full, policy, REQUIRED, old, suggestion="saturated")
    assert decide.open_next and decide.closed == 3 and decide.failed == 1
    assert not next_batch(*full, policy, REQUIRED, old, validations=1).open_next
    with pytest.raises(ValueError, match="history"):
        next_batch(*full, policy, REQUIRED, replace(old, outcomes=old.outcomes * 2))


def test_missing_worker_balance(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import WorkerFunds

    required = WorkerFunds(1, 1, 1, 1, 1, 1, preview=1)
    full = finished(tmp_path)
    policy = StopPolicy(10, 3, 2, required)
    blocked = next_batch(*full, policy, REQUIRED)
    assert blocked.reasons == ("resources",) and blocked.remaining == REQUIRED
    assert next_batch(*full, policy, required).open_next


@pytest.mark.parametrize("status", ["RUNNING", "NOT_ADMITTED"])
def test_unfinished_does_not_count(tmp_path: Path, status: str) -> None:
    plan, (b, a), _ = world(tmp_path, [])
    bad = archived(tmp_path, plan, 0, (stage(a.task_id, 0),), status=status)
    report = summarize_batch(plan, (bad, b))
    queues = route_feedback(report, (), Policy(1, 2))
    done, _, _ = finished(tmp_path / "example")
    recorded = replace(done, plan=plan, archives=(bad, b))
    with pytest.raises(ValueError, match="terminal"):
        next_batch(recorded, report, queues, StopPolicy(1, 3, 2, REQUIRED), REQUIRED)


def test_only_bound_settlements_may_open_next(tmp_path: Path) -> None:
    import json
    from .test_coverage import seal

    done, report, queues = finished(tmp_path)
    policy = StopPolicy(10, 3, 2, REQUIRED)
    assert next_batch(done, report, queues, policy, REQUIRED).open_next
    b, a = done.archives
    raw = json.loads(a.path.read_bytes())
    raw["action"] = {"delta": 999}
    changed = (b, replace(a, digest=seal(a.path, raw)))
    revised = summarize_batch(done.plan, changed)
    feedback = route_feedback(revised, (), queues.policy)
    with pytest.raises(ValueError, match="binding"):
        next_batch(replace(done, archives=changed), revised, feedback, policy, REQUIRED)


@pytest.mark.parametrize("field", ["proofs", "receipts", "calls", "missing", "intent", "audit", "closed", "pending"])
def test_check_terminal_before_deciding(tmp_path: Path, field: str) -> None:
    done, report, queues = finished(tmp_path)
    policy = StopPolicy(8, 3, 2, REQUIRED)
    assert next_batch(done, report, queues, policy, REQUIRED).open_next
    first = done.proofs[0].path
    if field == "proofs":
        done = replace(done, proofs=done.proofs[::-1])
    elif field == "receipts":
        done = replace(done, receipts=done.receipts[::-1])
    elif field == "calls":
        done = replace(done, calls=(0, 1))
    elif field == "intent":
        first.with_suffix("").unlink()
    elif field == "audit":
        (first.parent.parent / "settlements" / (done.receipts[0].event_id + ".json")).unlink()
    elif field == "pending":
        first.with_suffix(".pending").write_bytes(b"{}")
    elif field == "closed":
        first.with_suffix(".closed").unlink()
    else:
        done = replace(done, proofs=())
    with pytest.raises(ValueError, match="proof|binding"):
        next_batch(done, report, queues, policy, REQUIRED)
