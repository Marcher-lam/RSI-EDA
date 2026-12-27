"""Thread-safe, in-process budgets for a Runtime scheduler."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from math import inf, isfinite
from threading import Lock
from time import monotonic
from typing import Literal, TypeVar

Resource = Literal["drc", "preview", "api", "program", "measure", "sanity"]
State = Literal[
    "denied", "reserved", "cancelled", "charged", "not_started",
    "started", "completed", "failed",
]
T = TypeVar("T")


class BudgetExhausted(Exception):
    """A required count or time limit prevented this operation."""


@dataclass(frozen=True)
class Charge:
    """One requested invocation, identified by its originating Runtime event."""

    resource: Resource
    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    event_id: str
    purpose: str
    input_digest: str | None = None
    batch_id: str | None = None
    pair_id: str | None = None
    arm: str | None = None


@dataclass(frozen=True)
class Balance:
    """Reserved is outstanding. Charged includes launches that never started."""

    limit: int
    reserved: int = 0
    charged: int = 0
    started: int = 0
    completed: int = 0
    failed: int = 0
    not_started: int = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.reserved - self.charged


@dataclass(frozen=True)
class Event:
    request: Charge
    state: State
    timestamp: datetime
    reason: str
    elapsed_seconds: float


class Ledger:
    """One scope, e.g. group → batch → task → program.

    Each scope freezes its own quotas. Missing quotas are zero. Descendants
    share their root's lock and monotonic clock, and inherit tighter deadlines.
    """

    def __init__(
        self,
        name: str,
        limits: Mapping[Resource, int],
        *,
        parent: Ledger | None = None,
        seconds: float | None = None,
        api_timeout: float | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._limits = dict(limits)
        if any(type(n) is not int or n < 0 for n in self._limits.values()):
            raise ValueError("quotas must be nonnegative integers")
        for duration in (seconds, api_timeout):
            if duration is None:
                continue
            if isinstance(duration, bool) or not isfinite(duration) or duration < 0:
                raise ValueError("timeouts must be finite nonnegative numbers")

        self.name = name
        if parent is None:
            self._lock = Lock()
            self._clock = clock
            self._path: tuple[Ledger, ...] = (self,)
        else:
            self._lock = parent._lock
            self._clock = parent._clock
            self._path = (self, *parent._path)
        self._deadline = inf if seconds is None else self._clock() + seconds
        self._api_timeout = inf if api_timeout is None else api_timeout
        if parent is not None:
            self._deadline = min(self._deadline, parent._deadline)
            self._api_timeout = min(self._api_timeout, parent._api_timeout)

        self._closed = False
        self._events: list[Event] = []
        self._counts: defaultdict[Resource, Counter[State]] = defaultdict(Counter)
        self._active: dict[Permit, tuple[State, float]] = {}

    def close(self) -> None:
        """Stop new charges here and in descendants. Already charged calls can settle."""
        with self._lock:
            self._closed = True

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self._deadline - self._clock())

    @property
    def events(self) -> tuple[Event, ...]:
        with self._lock:
            return tuple(self._events)

    def balance(self, resource: Resource) -> Balance:
        with self._lock:
            return self._balance(resource)

    def _balance(self, resource: Resource) -> Balance:
        counts = self._counts[resource]
        return Balance(
            limit=self._limits.get(resource, 0),
            reserved=counts["reserved"] - counts["charged"] - counts["cancelled"],
            charged=counts["charged"],
            started=counts["started"],
            completed=counts["completed"],
            failed=counts["failed"],
            not_started=counts["not_started"],
        )

    def _timeout(self, resource: Resource, now: float, elapsed: float) -> float:
        remaining = self._deadline - now
        if resource == "api":
            return min(remaining, self._api_timeout - elapsed)
        return remaining

    def _record(
        self, request: Charge, state: State, reason: str = "", elapsed: float = 0
    ) -> None:
        """Append one transition to every affected scope under the shared lock."""
        event = Event(request, state, datetime.now(timezone.utc), reason, elapsed)
        for scope in self._path:
            scope._counts[request.resource][state] += 1
            scope._events.append(event)

    def _move(
        self, permit: Permit, expected: State, state: State, reason: str = ""
    ) -> float | None:
        with self._lock:
            active = self._active.get(permit)
            if active is None or active[0] != expected:
                raise RuntimeError(f"permit is not {expected}")

            if state == "charged" and any(scope._closed for scope in self._path):
                self._record(permit.request, "cancelled", "ledger closed")
                del self._active[permit]
                raise BudgetExhausted("ledger closed")
            now = self._clock()
            # Waiting for launch occupies a slot but is not tool time.
            charged_at = now if expected == "reserved" else active[1]
            elapsed = now - charged_at
            timeout = self._timeout(permit.request.resource, now, elapsed)
            if state in ("charged", "completed") and timeout <= 0:
                expired: State = "cancelled" if state == "charged" else "failed"
                self._record(permit.request, expired, "time exhausted", elapsed)
                del self._active[permit]
                raise BudgetExhausted("time exhausted")

            self._record(permit.request, state, reason, elapsed)
            if state in ("charged", "started"):
                self._active[permit] = state, charged_at
            else:
                del self._active[permit]
            return None if timeout == inf else timeout


@dataclass(frozen=True, eq=False)
class Permit:
    """A single reservation. Only the object issued by reserve can consume it."""

    _ledger: Ledger
    request: Charge

    def belongs_to(self, ledger: Ledger) -> bool:
        """Identify the issuing scope, even if another scope saw the same charge."""
        return self._ledger is ledger

    @property
    def deadline(self) -> float | None:
        """Absolute deadline in the ledger's monotonic clock for a live charge."""
        book = self._ledger
        with book._lock:
            active = book._active.get(self)
            if active is None or active[0] == "reserved":
                raise RuntimeError("no live charge")
            bound = active[1] + book._api_timeout if self.request.resource == "api" else inf
            bound = min(bound, book._deadline)
            return None if bound == inf else bound

    def start(self, launch: Callable[[float | None], T]) -> T:
        """Charge once, then launch outside the lock with the remaining seconds.

        The callback returns a handle on actual start and raises only if launch
        failed. The caller enforces the timeout while waiting for that handle's
        result, then reports complete() or fail(reason).
        """
        timeout = self._ledger._move(self, "reserved", "charged")
        try:
            handle = launch(timeout)
        except BaseException as exc:
            # A broken exception formatter must not mask a launch failure.
            try:
                message = str(exc)
            except BaseException:
                message = ""
            reason = message or type(exc).__name__
            self._ledger._move(self, "charged", "not_started", reason)
            raise
        self._ledger._move(self, "charged", "started")
        return handle

    def cancel(self, reason: str) -> None:
        """Release an unused reservation without a charge."""
        self._ledger._move(self, "reserved", "cancelled", reason)

    def complete(self) -> None:
        self._ledger._move(self, "started", "completed")

    def fail(self, reason: str) -> None:
        self._ledger._move(self, "started", "failed", reason)


def reserve(ledger: Ledger, request: Charge) -> Permit:
    """Hold one slot atomically across all scopes or raise BudgetExhausted."""
    with ledger._lock:
        if any(scope._closed for scope in ledger._path):
            ledger._record(request, "denied", "ledger closed")
            raise BudgetExhausted("ledger closed")
        now = ledger._clock()
        if ledger._timeout(request.resource, now, 0) <= 0:
            ledger._record(request, "denied", "time exhausted")
            raise BudgetExhausted("time exhausted")
        for scope in ledger._path:
            if scope._balance(request.resource).remaining <= 0:
                reason = f"{scope.name} exhausted {request.resource}"
                ledger._record(request, "denied", reason)
                raise BudgetExhausted(reason)

        permit = Permit(ledger, request)
        ledger._active[permit] = "reserved", now
        ledger._record(request, "reserved")
        return permit
