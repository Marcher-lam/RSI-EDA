"""Real-component formal adapter with an explicit ToolGateway and frozen grant.

Every external effect (KLayout, docker/worker, subprocesses, file/asset reads)
is delegated to an injected ``ToolGateway``.  No real gateway implementation is
provided here and no tool is started at import or construction.  Offline tests
inject a recording fake gateway.

The adapter maps accepted main-line pure components to the formal runtime
boundaries:

* D02 ``block/environment.py:check_install``/``install_problem``
* D07 ``block/connectivity.py:compare_routes``
* D08 ``block/normalize.py:normalize_block``
* D09 ``block/sanity.py:run_sanity``
* G2 ``gates/g2.py:judge``
* ``physical/full_drc.py`` / R99 interfaces arrive as typed DRC reports

Authorization fails closed before any gateway call: a missing or altered
frozen ``FormalManifest``, an authorization mismatch, a tool category missing
from the frozen allowlist, or a material path outside the frozen roots raises
``PermissionError``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import AssetSet
from rsi_eda.block.connectivity import Extraction, RouteLayout, compare_routes
from rsi_eda.block.environment import (
    InstallCheck,
    Installation,
    InstallProfile,
    check_install,
    install_problem,
)
from rsi_eda.block.normalize import ReportParser, normalize_block
from rsi_eda.block.sanity import ProcessResult, SanityCandidate, run_sanity
from rsi_eda.drs.formal_model import FormalManifest, is_digest
from rsi_eda.drs.formal_runtime import FormalSideSpec, FormalStageResult
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.memory.request import canonical_digest
from rsi_eda.runtime.binding import MarkerFact, Verification

StageName = Literal["initial", "final"]
_STATUSES = frozenset({"PASSED", "REJECTED", "UNVERIFIED", "INVALID"})
_HARD = frozenset({"PASSED", "REJECTED", "UNVERIFIED"})


class FormalAdapterError(ValueError):
    """A fail-closed adapter, evidence or report problem."""


@dataclass(frozen=True)
class DrcReport:
    """Raw DRC evidence returned by a gateway for one side and stage."""

    gds_sha256: str
    report_sha256: str
    hard_status: str = "PASSED"
    markers: tuple[tuple[str, str, int], ...] = ()
    confounded: bool = False
    reason: str = ""


@dataclass(frozen=True)
class AdapterGrant:
    """Frozen manifest and authorized roots; every gateway effect is checked."""

    manifest: FormalManifest | None
    authorization: str
    allowed_roots: tuple[Path, ...]


@dataclass(frozen=True)
class AdapterMaterials:
    """Frozen offline inputs for the adapter (all paths must stay in granted roots)."""

    assets: AssetSet
    expected_install: Installation
    scripts: Mapping[str, Path]
    gds: Mapping[str, Path]
    reports: Mapping[str, Path]
    case: str
    workdir: Path
    targets: tuple[tuple[str, str], ...] = ()


class ToolGateway(Protocol):
    """All external effects.  The real gateway is injected by a later stage."""

    def measure_install(self, phase: str, request: FormalSideSpec) -> Installation: ...

    def register_routes(self, request: FormalSideSpec
                        ) -> tuple[RouteLayout, RouteLayout, Extraction]: ...

    def report_parser(self, request: FormalSideSpec) -> ReportParser: ...

    def sanity_run(self, command: tuple[str, ...]) -> ProcessResult: ...

    def drc_report(self, request: FormalSideSpec, stage: StageName,
                   action: str) -> DrcReport: ...


def require_tool_access(grant: AdapterGrant, tool: str) -> FormalManifest:
    """Fail closed unless the frozen manifest allows exactly this tool category."""
    manifest = grant.manifest
    if manifest is None:
        raise PermissionError("missing formal manifest")
    manifest.verify()
    if not isinstance(grant.authorization, str) or not grant.authorization:
        raise PermissionError("missing formal authorization")
    if grant.authorization != manifest.authorization:
        raise PermissionError("authorization does not match manifest")
    if tool not in manifest.tools:
        raise PermissionError(f"tool not authorized: {tool}")
    return manifest


def _resolved_root(root: Path) -> Path:
    if not isinstance(root, Path) or not root.is_absolute():
        raise PermissionError("allowed roots must be absolute")
    resolved = root.resolve()
    if resolved != root:
        raise PermissionError("allowed roots must be resolved paths")
    return resolved


def _within(path: Path, roots: tuple[Path, ...], label: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise PermissionError(f"{label} must be absolute")
    resolved = path.resolve()
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        raise PermissionError(f"{label} outside frozen roots")
    return resolved


def _check_markers(markers: object) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(markers, tuple):
        raise FormalAdapterError("invalid marker list")
    rows: list[tuple[str, str, int]] = []
    for item in markers:
        if (not isinstance(item, tuple) or len(item) != 3
                or not isinstance(item[0], str) or not item[0].strip()
                or not isinstance(item[1], str) or not item[1].strip()
                or type(item[2]) is not int or item[2] < 1):
            raise FormalAdapterError("invalid marker entry")
        rows.append((item[0], item[1], item[2]))
    return tuple(rows)


def _marker_texts(markers: tuple[tuple[str, str, int], ...]) -> tuple[str, ...]:
    return tuple(f"{rule}:{key}:{mult}" for rule, key, mult in markers)


def _digest(value: object, label: str) -> None:
    if not is_digest(value):
        raise FormalAdapterError(f"invalid {label} digest")


class FormalAdapter:
    """FormalRuntime implementation backed by a ToolGateway and pure components."""

    def __init__(self, gateway: ToolGateway, grant: AdapterGrant,
                 materials: AdapterMaterials) -> None:
        if not isinstance(grant.allowed_roots, tuple) or not grant.allowed_roots:
            raise PermissionError("missing allowed roots")
        roots = tuple(_resolved_root(root) for root in grant.allowed_roots)
        self._roots = roots
        self._gateway = gateway
        self._grant = grant
        self._materials = materials
        _within(materials.assets.root, roots, "assets root")
        _within(materials.workdir, roots, "workdir")
        for label, table in (("script", materials.scripts),
                             ("gds", materials.gds),
                             ("report", materials.reports)):
            for side in ("C", "T"):
                if side not in table:
                    raise PermissionError(f"missing {label} for side {side}")
                _within(table[side], roots, f"{label} path")
        for entry in materials.assets.entries.values():
            _within(entry.path, roots, "asset path")
        self._installs: dict[str, dict[str, Installation]] = {}
        self._identities: dict[str, str] = {}
        self._official: dict[tuple[str, str], object] = {}
        self._reports: dict[tuple[str, str], DrcReport] = {}
        self._markers: dict[tuple[str, str], tuple[tuple[str, str, int], ...]] = {}

    # ------------------------------------------------------------ authorization

    def _authorize(self, tool: str, request: FormalSideSpec) -> None:
        require_tool_access(self._grant, tool)
        design = request.design
        for label, table in (("script", self._materials.scripts),
                             ("gds", self._materials.gds),
                             ("report", self._materials.reports)):
            _within(table[request.side], self._roots, f"{label} path")
        if request.side not in ("C", "T"):
            raise FormalAdapterError("invalid side")
        _ = design

    # ----------------------------------------------------------------- boundaries

    def install_before(self, request: FormalSideSpec) -> str:
        self._authorize("install_before", request)
        measured = self._gateway.measure_install("before", request)
        if not isinstance(measured, Installation):
            raise FormalAdapterError("invalid installation measurement")
        self._installs[request.side] = {"before": measured}
        profile = InstallProfile(expected=self._materials.expected_install,
                                 measured={f"{SYSTEM_NAME}:before": measured})
        check = check_install(self._materials.assets, profile, SYSTEM_NAME, "before")
        problem = install_problem((check,))
        if problem or not check.valid:
            raise FormalAdapterError("install before: " + (problem or "; ".join(check.issues)))
        identity = canonical_digest({"versions": dict(check.versions),
                                     "dependencies": dict(check.dependencies)})
        self._identities[request.side] = identity
        return identity

    def install_after(self, request: FormalSideSpec) -> str:
        self._authorize("install_after", request)
        before = self._installs.get(request.side, {}).get("before")
        if before is None:
            raise FormalAdapterError("missing before installation")
        measured = self._gateway.measure_install("after", request)
        if not isinstance(measured, Installation):
            raise FormalAdapterError("invalid installation measurement")
        self._installs[request.side]["after"] = measured
        profile = InstallProfile(
            expected=self._materials.expected_install,
            measured={f"{SYSTEM_NAME}:before": before, f"{SYSTEM_NAME}:after": measured})
        checks: tuple[InstallCheck, ...] = (
            check_install(self._materials.assets, profile, SYSTEM_NAME, "before"),
            check_install(self._materials.assets, profile, SYSTEM_NAME, "after"))
        problem = install_problem(checks)
        after = checks[1]
        if problem or not after.valid:
            raise FormalAdapterError("install after: " + (problem or "; ".join(after.issues)))
        identity = canonical_digest({"versions": dict(after.versions),
                                     "dependencies": dict(after.dependencies)})
        if identity != self._identities.get(request.side):
            raise FormalAdapterError("install identity changed")
        return identity

    def route(self, request: FormalSideSpec) -> str:
        self._authorize("route", request)
        result = self._gateway.register_routes(request)
        if not isinstance(result, tuple) or len(result) != 3:
            raise FormalAdapterError("invalid route evidence")
        reference, candidate, extraction = result
        if (not isinstance(reference, RouteLayout)
                or not isinstance(candidate, RouteLayout)
                or not isinstance(extraction, Extraction)):
            raise FormalAdapterError("invalid route evidence types")
        check = compare_routes(reference, candidate, extraction)
        if check.status != "PASSED":
            raise FormalAdapterError(f"route {check.status}: {check.reason}")
        return canonical_digest({"status": check.status, "reason": check.reason,
                                 "scope": list(check.scope)})

    def normalize(self, request: FormalSideSpec) -> str:
        self._authorize("normalize", request)
        parser = self._gateway.report_parser(request)
        raw = self._materials.reports[request.side]
        script = self._materials.scripts[request.side]
        report = normalize_block(raw, script, self._materials.case, parser)
        if report.status != "OK":
            raise FormalAdapterError(f"normalize {report.status}: {report.reason}")
        self._official[request.side, "normalize"] = report
        return canonical_digest({"status": report.status, "raw": report.raw_sha256,
                                 "positions": [list(item) for item in report.positions]})

    def sanity(self, request: FormalSideSpec) -> str:
        self._authorize("sanity", request)
        out = self._materials.workdir / f"sanity-{request.pair_id}-{request.side}"
        if out.exists():
            raise FormalAdapterError("sanity output already exists")
        candidate = SanityCandidate(self._materials.scripts[request.side],
                                    self._materials.gds[request.side])
        check = run_sanity(self._materials.assets, candidate, out,
                           run=self._gateway.sanity_run)
        if check.status != "PASSED":
            raise FormalAdapterError(f"sanity {check.status}: {check.reason}")
        return "clean"

    def _report(self, request: FormalSideSpec, stage: StageName,
                action: str) -> DrcReport:
        report = self._gateway.drc_report(request, stage, action)
        if not isinstance(report, DrcReport):
            raise FormalAdapterError("invalid DRC report")
        _digest(report.gds_sha256, "gds")
        _digest(report.report_sha256, "report")
        if report.hard_status not in _STATUSES:
            raise FormalAdapterError("invalid DRC hard status")
        if not isinstance(report.confounded, bool) or not isinstance(report.reason, str):
            raise FormalAdapterError("invalid DRC report fields")
        markers = _check_markers(report.markers)
        self._reports[request.side, stage] = report
        self._markers[request.side, stage] = markers
        return report

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        self._authorize("initial_drc", request)
        report = self._report(request, "initial", "")
        markers = self._markers[request.side, "initial"]
        if report.hard_status == "PASSED" and not report.reason:
            status = "ADMITTED"
        elif report.hard_status == "UNVERIFIED" or report.reason:
            status = "UNVERIFIED"
        else:
            status = "REJECTED"
        design = request.design
        return FormalStageResult(
            request.side, "initial", status, report.report_sha256,
            report.gds_sha256, outcome="violation" if markers else "clean",
            rule_bundle=design.rule_bundle, unit=design.unit,
            measure=design.measure, markers=_marker_texts(markers),
            confounded=report.confounded, reason=report.reason)

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        self._authorize("final_drc", request)
        if action != request.action or action != request.design.action:
            raise FormalAdapterError("registered action mismatch")
        if not isinstance(initial, FormalStageResult) or initial.side != request.side:
            raise FormalAdapterError("invalid initial report binding")
        stored_initial = self._reports.get((request.side, "initial"))
        prior = self._markers.get((request.side, "initial"))
        if (stored_initial is None or prior is None
                or initial.report_digest != stored_initial.report_sha256
                or initial.gds_sha256 != stored_initial.gds_sha256):
            raise FormalAdapterError("initial report binding missing")
        report = self._report(request, "final", action)
        if report.report_sha256 == initial.report_digest:
            raise FormalAdapterError("final report digest did not change")
        markers = self._markers[request.side, "final"]
        initial_sites = {(rule, key) for rule, key, _ in prior}
        new_via = any(rule == "VIA" and (rule, key) not in initial_sites
                      for rule, key, _ in markers)
        status = "REPORTED" if report.hard_status == "PASSED" and not report.reason else "UNVERIFIED"
        design = request.design
        return FormalStageResult(
            request.side, "final", status, report.report_sha256, report.gds_sha256,
            action_digest=sha256(action.encode()).hexdigest(),
            hard_status=report.hard_status,
            outcome="violation" if markers else "clean",
            rule_bundle=design.rule_bundle, unit=design.unit,
            measure=design.measure, markers=_marker_texts(markers), new_via=new_via,
            confounded=report.confounded, reason=report.reason)

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        self._authorize("g2", request)
        if (not isinstance(initial, FormalStageResult)
                or not isinstance(final, FormalStageResult)
                or initial.side != request.side or final.side != request.side):
            raise FormalAdapterError("invalid G2 stage binding")
        prior = self._markers.get((request.side, "initial"))
        current = self._markers.get((request.side, "final"))
        if prior is None or current is None:
            raise FormalAdapterError("missing DRC markers for G2")
        parent_facts = tuple(MarkerFact(rule, key, mult) for rule, key, mult in prior)
        candidate_facts = tuple(MarkerFact(rule, key, mult) for rule, key, mult in current)
        hard: Literal["PASSED", "REJECTED", "UNVERIFIED"] = "UNVERIFIED"
        if final.hard_status == "PASSED":
            hard = "PASSED"
        elif final.hard_status == "REJECTED":
            hard = "REJECTED"
        status: Literal["VERIFIED", "UNVERIFIED", "INVALID"] = "VERIFIED"
        reason = ""
        if final.hard_status == "INVALID":
            status, reason = "INVALID", final.reason or "invalid report"
        verification = Verification(
            status=status, reason=reason,
            parent_digest=initial.gds_sha256, candidate_digest=final.gds_sha256,
            revision=final.action_digest or None,
            verification_id=final.report_digest,
            report_sha256=final.report_digest,
            parent_verification_id=initial.report_digest,
            parent_report_sha256=initial.report_digest,
            parent_gds_sha256=initial.gds_sha256,
            candidate_facts=candidate_facts, parent_facts=parent_facts,
            hard_status=hard, hard_items=(),
            catalog=_catalog(prior))
        targets = self._materials.targets
        if not targets:
            targets = tuple(sorted({(rule, key) for rule, key, _ in prior}))
        policy = Policy("target_strict",
                        tuple(Location(rule, key) for rule, key in targets))
        verdict = judge(verification, policy)
        return str(verdict.decision)


def _catalog(markers: tuple[tuple[str, str, int], ...]) -> tuple[str, ...]:
    rules = sorted({rule for rule, _, _ in markers})
    return tuple(rules) if rules else ("SPACE",)

