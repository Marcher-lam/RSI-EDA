"""Formal W-arm joint launch: DeepSeek Explore answers one JSON object."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rsi_eda.actor.session import Service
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
