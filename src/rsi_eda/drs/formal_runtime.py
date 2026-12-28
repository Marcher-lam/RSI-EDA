"""Formal runtime boundary and manifest gate for the parallel P99 path.

Real tools (KLayout, DRC, containers, sanity/verify/roundtrip steps) are never
started here and never at import.  A real stage must inject an implementation
of ``FormalRuntime`` that wraps the already accepted pure components:

* D02 ``block/environment.py`` installation identity before/after
* D07 ``block/connectivity.py`` routing, D08 ``block/normalize.py``
* D09 ``block/sanity.py`` and ``repair/block_backend.py:booked_sanity``
* D10 ``block/verify.py``, D11 ``block/roundtrip.py``
* R99 ``repair/block_backend.py`` and the ``physical/full_drc.py`` interface

Every boundary call through ``AuthorizedRuntime`` first verifies the frozen
manifest (non-empty authorization and tool allowlist); a missing or altered
manifest fails closed before the injected runtime sees the call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from rsi_eda.drs.formal_model import (
    FormalClaim,
    FormalDesign,
    FormalManifest,
    PairBooking,
    Side,
)
from rsi_eda.memory.request import canonical_digest

BOUNDARIES = (
    "install_before", "install_after", "route", "normalize", "sanity",
    "initial_drc", "final_drc", "g2",
)


@dataclass(frozen=True)
class FormalSideSpec:
    side: Side
    pair_id: str
    base_digest: str
    start_digest: str
    initial_state: str
    expected: str
    action: str
    rule_bundle: str
    unit: str
    measure: tuple[int, int]
    derived: tuple[str, ...]
    block: str
    inputs: tuple[str, ...]
    seed: int
    claim_id: str
    design: FormalDesign


@dataclass(frozen=True)
class FormalStageResult:
    side: Side
    stage: Literal["initial", "final"]
    status: str
    report_digest: str
    gds_sha256: str
    action_digest: str = ""
    hard_status: str = ""
    outcome: str = ""
    rule_bundle: str = ""
    unit: str = ""
    measure: tuple[int, int] | None = None
    markers: tuple[str, ...] = ()
    new_via: bool = False
    confounded: bool = False
    reason: str = ""
    target_rule: str = ""
    initial_target_count: int = 0
    target_new_count: int = 0
    target_remaining_count: int = 0
    new_locations: tuple[str, ...] = ()


def derive_formal_sides(claim: FormalClaim, design: FormalDesign,
                        booking: PairBooking) -> tuple[FormalSideSpec, FormalSideSpec]:
    """Both arms share one frozen baseline; each side derives its registered start."""
    design.validate()
    base = canonical_digest((booking.base_commit, booking.base_snapshot, booking.block,
                             list(booking.inputs), booking.seed, claim.claim_id,
                             claim.metric, claim.action, list(claim.expected)))
    specs = []
    sides: tuple[Literal["C", "T"], Literal["C", "T"]] = ("C", "T")
    for index, side in enumerate(sides):
        initial = design.initial[index]
        expected = design.expected[index]
        start = canonical_digest((base, side, initial, expected, design.action,
                                  design.rule_bundle, design.unit,
                                  list(design.measure), list(design.derived)))
        specs.append(FormalSideSpec(
            side, booking.pair_id, base, start, initial, expected, design.action,
            design.rule_bundle, design.unit, design.measure, design.derived,
            booking.block, booking.inputs, booking.seed, claim.claim_id, design))
    return specs[0], specs[1]


@runtime_checkable
class FormalRuntime(Protocol):
    """Injectable formal boundaries.  No implementation here launches a tool."""

    def install_before(self, request: FormalSideSpec) -> str: ...

    def install_after(self, request: FormalSideSpec) -> str: ...

    def route(self, request: FormalSideSpec) -> str: ...

    def normalize(self, request: FormalSideSpec) -> str: ...

    def sanity(self, request: FormalSideSpec) -> str: ...

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult: ...

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult: ...

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str: ...


class AuthorizedRuntime:
    """Fail-closed wrapper checking the frozen manifest before every boundary."""

    def __init__(self, manifest: FormalManifest | None, inner: FormalRuntime) -> None:
        self.manifest = manifest
        self.inner = inner

    def _require(self, tool: str) -> None:
        manifest = self.manifest
        if manifest is None:
            raise PermissionError("missing formal manifest")
        manifest.verify()
        if tool not in manifest.tools:
            raise PermissionError(f"tool not authorized: {tool}")

    def install_before(self, request: FormalSideSpec) -> str:
        self._require("install_before")
        return self.inner.install_before(request)

    def install_after(self, request: FormalSideSpec) -> str:
        self._require("install_after")
        return self.inner.install_after(request)

    def route(self, request: FormalSideSpec) -> str:
        self._require("route")
        return self.inner.route(request)

    def normalize(self, request: FormalSideSpec) -> str:
        self._require("normalize")
        return self.inner.normalize(request)

    def sanity(self, request: FormalSideSpec) -> str:
        self._require("sanity")
        return self.inner.sanity(request)

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        self._require("initial_drc")
        return self.inner.initial_drc(request)

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        self._require("final_drc")
        return self.inner.final_drc(request, initial, action)

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        self._require("g2")
        return self.inner.g2(request, initial, final)


def require_manifest(manifest: FormalManifest | None, tool: str) -> FormalManifest:
    """Standalone gate for adapter code that is injected outside this module."""
    if manifest is None:
        raise PermissionError("missing formal manifest")
    manifest.verify()
    if tool not in manifest.tools:
        raise PermissionError(f"tool not authorized: {tool}")
    return manifest
