"""Formal E2 driver helpers: one live DeepSeek repair Session per attempt."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256

from rsi_eda.actor.model_service import (
    DeepSeekGrant, DeepSeekLiveService, DeepSeekRepairRoute,
)
from rsi_eda.actor.session import SessionActor
from rsi_eda.evaluation.isolation import RunScope


def formal_repair_profile(route: DeepSeekRepairRoute) -> dict[str, str]:
    """The registered ``Profile`` identity fields for the formal repair route.

    ``route``, ``prompt`` (sha256) and ``actor_frozen`` are exactly what a
    Session built by :func:`formal_repair_actor` freezes, so ``_CheckedActor``
    can check the live actor against the registered E2 profile.
    """
    frozen = route.frozen
    return dict(route=frozen.route,
                prompt=sha256(frozen.prompt.encode()).hexdigest(),
                actor_frozen=frozen.digest)


def formal_repair_actor(
    route: DeepSeekRepairRoute, grant: DeepSeekGrant, secret: str,
) -> Callable[[RunScope], SessionActor]:
    """Build the formal E2 repair Actor factory: a fresh live Session per attempt.

    Each call builds its own ``DeepSeekLiveService`` (so one attempt's failed
    call cannot close another attempt's gate) and binds the Session to the
    attempt's repair charge identity ``(scope.session, scope.pair.block)``,
    which is the run/task every ``run_rsi_eda`` repair charge is booked under.
    """

    def actor(scope: RunScope) -> SessionActor:
        service = DeepSeekLiveService(route, grant, secret=secret)
        return SessionActor(service.session(scope.session, scope.pair.block))

    return actor
