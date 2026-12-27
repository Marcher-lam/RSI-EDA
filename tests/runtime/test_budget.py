from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from rsi_eda.runtime.budget import (
    Balance,
    BudgetExhausted,
    Charge,
    Ledger,
    Permit,
    Resource,
    reserve,
)


INITIAL = Charge(
    resource="drc",
    run_id="run",
    task_id="task",
    revision=2,
    attempt_id=1,
    event_id="a",
    purpose="initial",
    input_digest="gds",
)


@pytest.mark.parametrize("shared_parent", [False, True], ids=["same-task", "siblings"])
def test_last_slot(shared_parent: bool) -> None:
    ledger = Ledger("task", {"drc": 1})
    gate = Barrier(2, timeout=5)

    def compete(event_id: str) -> Permit | None:
        request = replace(INITIAL, event_id=event_id)
        account = Ledger(event_id, {"drc": 1}, parent=ledger) if shared_parent else ledger
        gate.wait()
        try:
            return reserve(account, request)
        except BudgetExhausted:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        permits = list(pool.map(compete, ("a", "b")))
    winners = [permit for permit in permits if permit is not None]
    assert len(winners) == 1
    assert ledger.balance("drc") == Balance(limit=1, reserved=1)
    assert ledger.balance("drc").remaining == 0

    permit = winners[0]
    assert permit.start(lambda timeout: "process") == "process"
    assert ledger.balance("drc") == Balance(limit=1, charged=1, started=1)
    permit.complete()
    assert ledger.balance("drc") == Balance(limit=1, charged=1, started=1, completed=1)
    with pytest.raises(RuntimeError):
        permit.fail("already finished")
    with pytest.raises(RuntimeError):
        permit.start(lambda timeout: pytest.fail("duplicate launch"))


def test_initial_failure_and_retries() -> None:
    ledger = Ledger("task", {"drc": 3})
    initial = INITIAL
    first = reserve(ledger, initial)
    first.start(lambda timeout: None)
    first.fail("tool timeout")
    assert ledger.balance("drc") == Balance(limit=3, charged=1, started=1, failed=1)

    def unavailable(timeout: float | None) -> None:
        assert ledger.balance("drc").charged == 2
        raise OSError("tool missing")

    retry = replace(initial, purpose="retry", attempt_id=2, event_id="b")
    with pytest.raises(OSError, match="tool missing"):
        reserve(ledger, retry).start(unavailable)
    assert ledger.balance("drc") == Balance(
        limit=3, charged=2, started=1, failed=1, not_started=1
    )

    last = replace(retry, attempt_id=3, event_id="c")
    permit = reserve(ledger, last)
    permit.start(lambda timeout: None)
    permit.complete()
    assert ledger.balance("drc") == Balance(
        limit=3, charged=3, started=2, completed=1, failed=1, not_started=1
    )
    assert ledger.balance("drc").remaining == 0
    events = ledger.events
    assert [(e.request, e.state) for e in events] == [
        (initial, "reserved"),
        (initial, "charged"),
        (initial, "started"),
        (initial, "failed"),
        (retry, "reserved"),
        (retry, "charged"),
        (retry, "not_started"),
        (last, "reserved"),
        (last, "charged"),
        (last, "started"),
        (last, "completed"),
    ]
    assert events[3].reason == "tool timeout"
    assert events[6].reason == "tool missing"
    assert all(e.timestamp.utcoffset() is not None for e in events)


@pytest.mark.parametrize("blocked", ["program", "task", "batch", "group"])
def test_zero_quota(blocked: str) -> None:
    scopes: dict[str, Ledger] = {}
    parent = None
    for name in ("group", "batch", "task", "program"):
        limits: dict[Resource, int] = {"drc": 0 if name == blocked else 1, "preview": 1}
        parent = Ledger(name, limits, parent=parent)
        scopes[name] = parent
        limits["drc"] = 10  # Later configuration edits must not unfreeze a zero.

    launched: list[str] = []
    drc = replace(INITIAL, purpose="candidate")
    with pytest.raises(BudgetExhausted, match=blocked):
        reserve(scopes["program"], drc).start(lambda timeout: launched.append("drc"))
    assert launched == []
    for name, scope in scopes.items():
        assert scope.balance("drc") == Balance(limit=0 if name == blocked else 1)

    ledger = Ledger(blocked, {"preview": 1, "drc": 1})
    preview = replace(drc, resource="preview", event_id="b")
    permit = reserve(ledger, preview)
    permit.start(lambda timeout: launched.append("preview"))
    permit.complete()
    with pytest.raises(BudgetExhausted, match="preview"):
        reserve(ledger, replace(preview, event_id="c")).start(
            lambda timeout: launched.append("extra preview")
        )
    assert ledger.balance("drc").remaining == 1
    check = reserve(ledger, drc)
    check.start(lambda timeout: launched.append("drc"))
    check.complete()
    assert launched == ["preview", "drc"]
    assert ledger.balance("preview").remaining == ledger.balance("drc").remaining == 0


def test_independent_resources_and_release() -> None:
    resources: tuple[Resource, ...] = (
        "api", "program", "preview", "measure", "sanity", "drc"
    )
    limits = {resource: 1 for resource in resources}
    batch = Ledger("batch", limits)
    task = Ledger("task", limits, parent=batch)
    request = replace(INITIAL, event_id="hold", purpose="candidate", batch_id="b1")
    held = reserve(task, request)
    for resource in resources[:-1]:
        call = replace(request, resource=resource, event_id=resource)
        permit = reserve(task, call)
        permit.start(lambda timeout: None)
        permit.complete()
        assert task.balance(resource) == Balance(limit=1, charged=1, started=1, completed=1)
        assert batch.balance(resource) == task.balance(resource)

    assert batch.balance("drc") == Balance(limit=1, reserved=1)
    held.cancel("candidate discarded")
    assert task.balance("drc") == batch.balance("drc") == Balance(limit=1)
    with pytest.raises(RuntimeError):
        held.start(lambda timeout: pytest.fail("cancelled permit"))
    assert batch.events[-1].state == "cancelled"
    assert batch.events[-1].request == request
    assert batch.events[-1].reason == "candidate discarded"
    assert batch.balance("api").remaining == 0


def test_deadlines_rechecked_before_launch() -> None:
    now = 100.0
    task = Ledger("task", {"drc": 2}, seconds=5, clock=lambda: now)
    program = Ledger("program", {"drc": 2}, parent=task, seconds=20)
    request = replace(INITIAL, revision=1)
    permit = reserve(program, request)
    held = reserve(program, replace(request, event_id="b", purpose="candidate"))
    now += 2
    assert permit.start(lambda timeout: timeout) == 3
    now += 1
    permit.complete()
    assert task.events[-1].elapsed_seconds == 1
    assert program.remaining_seconds == 2
    now += 2
    launched: list[float | None] = []
    with pytest.raises(BudgetExhausted, match="time"):
        held.start(launched.append)
    assert launched == []
    assert program.remaining_seconds == 0
    assert task.balance("drc") == Balance(limit=2, charged=1, started=1, completed=1)
    with pytest.raises(BudgetExhausted, match="time"):
        reserve(program, replace(request, event_id="c"))


def test_api_timeout_is_per_call() -> None:
    now = 10.0
    task = Ledger(
        "task", {"api": 2, "drc": 1}, seconds=8, api_timeout=3, clock=lambda: now
    )
    request = replace(INITIAL, resource="api", purpose="model", input_digest=None)
    call = reserve(task, request)
    assert call.start(lambda timeout: timeout) == 3
    now += 4
    with pytest.raises(BudgetExhausted, match="time"):
        call.complete()
    assert task.events[-1].state == "failed"
    assert task.events[-1].elapsed_seconds == 4
    assert task.remaining_seconds == 4
    check = reserve(task, replace(request, resource="drc", event_id="b"))
    assert check.start(lambda timeout: timeout) == 4
    now += 2
    check.complete()
    retry = reserve(task, replace(request, attempt_id=2, event_id="c"))
    assert retry.start(lambda timeout: timeout) == 2
    retry.complete()
    assert task.balance("api") == Balance(
        limit=2, charged=2, started=2, completed=1, failed=1
    )


def test_missing_quota_never_launches() -> None:
    group = Ledger("group", {"sanity": 1})
    task = Ledger("task", {"drc": 1}, parent=group)
    request = replace(INITIAL, revision=1)
    with pytest.raises(BudgetExhausted, match="group"):
        reserve(task, request).start(lambda timeout: pytest.fail("missing DRC budget"))
    assert group.balance("drc").remaining == 0
    assert task.balance("drc").remaining == 1
    assert task.events[-1].state == "denied"
    assert task.events[-1].request == request
    assert "group" in task.events[-1].reason


@pytest.mark.parametrize("count", [-1, True])
def test_invalid_quota(count: int) -> None:
    with pytest.raises(ValueError):
        Ledger("task", {"drc": count})


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), float("inf"), True, False])
def test_invalid_seconds(seconds: float) -> None:
    with pytest.raises(ValueError):
        Ledger("task", {"drc": 1}, seconds=seconds)
    with pytest.raises(ValueError):
        Ledger("task", {"api": 1}, api_timeout=seconds)


class UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("format failed")


@pytest.mark.parametrize("error", [TimeoutError(), UnprintableError()], ids=["empty", "broken"])
def test_launch_failure_without_message(error: Exception) -> None:
    ledger = Ledger("task", {"drc": 1})

    def unavailable(timeout: float | None) -> None:
        raise error

    permit = reserve(ledger, INITIAL)
    with pytest.raises(type(error)) as caught:
        permit.start(unavailable)
    assert caught.value is error
    assert ledger.balance("drc") == Balance(limit=1, charged=1, not_started=1)
    assert ledger.events[-1].state == "not_started"
    assert ledger.events[-1].reason == type(error).__name__


def test_permit_identifies_issuing_ledger_even_when_request_is_reused() -> None:
    group = Ledger("group", {"drc": 2})
    first = Ledger("first", {"drc": 1}, parent=group)
    second = Ledger("second", {"drc": 1}, parent=group)
    old = reserve(first, INITIAL)
    old.cancel("unused")
    current = reserve(second, INITIAL)
    assert current.belongs_to(second)
    assert not current.belongs_to(first)
    assert not current.belongs_to(group)
    current.cancel("done")
    assert group.balance("drc") == Balance(limit=2)


def test_api_deadline_survives_scheduling_pause() -> None:
    now = 100.0
    ledger = Ledger("task", {"api": 1}, api_timeout=45, clock=lambda: now)
    permit = reserve(ledger, replace(INITIAL, resource="api"))
    now += 2  # Waiting with a reservation consumes no request time.

    def launch(timeout: float | None) -> float | None:
        nonlocal now
        assert timeout == 45
        now += 12  # The callback didn't run immediately after the charge.
        return permit.deadline

    assert permit.start(launch) == 147
    now = 147
    with pytest.raises(BudgetExhausted):
        permit.complete()
    assert ledger.events[-1].elapsed_seconds == 45
    assert ledger.balance("api").charged == 1


@pytest.mark.parametrize(("resource", "seconds", "expected"), [
    ("api", 5, 105), ("api", None, 146), ("preview", 5, 105), ("preview", None, None),
])
def test_live_deadline_inherits_only_applicable_limits(
    resource: Resource, seconds: int | None, expected: float | None
) -> None:
    now = 100.0
    batch = Ledger("batch", {resource: 1}, seconds=seconds, api_timeout=45, clock=lambda: now)
    task = Ledger("task", {resource: 1}, parent=batch, api_timeout=60)
    permit = reserve(task, replace(INITIAL, resource=resource))
    with pytest.raises(RuntimeError):
        _ = permit.deadline
    now += 1
    assert permit.start(lambda _: permit.deadline) == expected
    assert permit.deadline == expected
    permit.complete()
    with pytest.raises(RuntimeError):
        _ = permit.deadline


def test_closed_scope_prohibits_new_charges_including_child_ledgers() -> None:
    root = Ledger("root", {"api": 5})
    task = Ledger("task", {"api": 3}, parent=root)
    before = Ledger("before", {"api": 2}, parent=task)
    request = replace(INITIAL, resource="api")
    permit = reserve(before, request)
    permit.start(lambda _: None)
    task.close()
    task.close()
    permit.complete()
    for index, scope in enumerate((task, before, Ledger("after", {"api": 1}, parent=task))):
        with pytest.raises(BudgetExhausted, match="closed"):
            reserve(scope, replace(request, event_id=f"blocked-{index}"))
    assert [e.state for e in task.events][-3:] == ["denied"] * 3
    assert task.balance("api") == Balance(limit=3, charged=1, started=1, completed=1)
    sibling = Ledger("sibling", {"api": 1}, parent=root)
    reserve(sibling, replace(request, event_id="independent")).cancel("unused")
    assert root.balance("api") == Balance(limit=5, charged=1, started=1, completed=1)


def test_reservation_cannot_start_after_parent_closed() -> None:
    parent = Ledger("task", {"measure": 2})
    child = Ledger("tool", {"measure": 2}, parent=parent)
    pending = reserve(child, replace(INITIAL, resource="measure"))
    parent.close()
    with pytest.raises(BudgetExhausted, match="closed"):
        pending.start(lambda _: pytest.fail("launched after close"))
    assert [event.state for event in child.events] == ["reserved", "cancelled"]
    assert parent.events == child.events
    assert parent.balance("measure") == child.balance("measure") == Balance(limit=2)
    with pytest.raises(RuntimeError):
        pending.cancel("already released")
