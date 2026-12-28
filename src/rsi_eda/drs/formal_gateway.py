"""Real ToolGateway for the formal P99 path, with an injected ToolExecutor.

Every external effect is delegated to a ``ToolExecutor``: installation probe,
frozen script/candidate byte reads, report-parser loading, candidate
materialization, render, raw DRC and official sanity launch.  The concrete
``RealToolExecutor`` builds fixed-image, network-none, read-only Docker/KLayout
commands (fixed sha256 digest, no pull, dropped capabilities,
no-new-privileges, finite timeout, no retry) but nothing here starts a tool at
import or construction; tests inject a recording fake executor and never run
subprocess/docker/KLayout.

Main-line components called directly, never re-implemented:

* D02 ``check_install``/``install_problem`` via ``install_checks``
* D07 ``route_layout``/``compare_routes`` via ``route_check``
* D08 ``normalize_block`` with the frozen ``ReportParser``
* D09 ``run_sanity`` and R99 ``booked_sanity`` ledger booking
* D10 ``verify_block`` for the six section 4.2.1 hard-check items
* D11 ``calibrate_case`` for the optional no-modification calibration
* R99 ``run_drc`` with a timed M10 ``drc`` permit and no retry
* D06 ``materialize_block`` is invoked by the real executor's candidate plan
* ``block/run_files.py`` is the exclusive-output contract; this gateway keeps
  every derived DRC/candidate/sanity directory as a fresh resolved path under
  the frozen workdir instead of opening a full repair ``RunFiles`` session

Injected through the executor: the installation probe (Docker image/version
probe), filesystem reads, frozen parser module loading, candidate action plan
and D06 materialization, KLayout render container, DRC container and official
sanity container.  The action-specific ``candidate_plan`` (``FormalSideSpec``
and action -> ``EditPermit``/``BlockDraft``) must come from frozen task
registration; without it the real executor refuses candidate preparation.

The gateway adds the frozen authorization gate (``FormalManifest``,
authorization and allowed roots) before any executor call, validates every
derived path under the frozen workdir/roots, requires one attempt per boundary
and side (no retry), and turns DRC/sanity/D10 failures into fail-closed
``GatewayError`` values that keep the original reason.  Pair-boundary
sanity/DRC use ``GatewayConfig.ledger``; D11 calibration is one separate
preflight attempt using the explicit ``calibration_ledger`` (never the pair
ledger) for its two DRCs and one sanity launch, with render bounded by its
timeout.  D10's policy verdict is diagnostic only: formal G2 is recomputed by
``FormalAdapter.g2`` from the mapped hard items and registered targets.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, cast

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import Asset, AssetSet
from rsi_eda.block.connectivity import (
    Extraction,
    RouteCheck,
    RouteLayout,
    route_layout,
)
from rsi_eda.block.environment import (
    InstallCheck,
    Installation,
    InstallProfile,
    check_install,
    install_problem,
)
from rsi_eda.block.materialize import (
    BlockCandidate,
    BlockDraft,
    RenderOutcome,
    materialize_block,
)
from rsi_eda.block.normalize import OfficialReport, ReportParser, normalize_block
from rsi_eda.block.permissions import EditPermit
from rsi_eda.block.roundtrip import (
    Calibration,
    RoundtripDrc,
    RoundtripPolicy,
    RoundtripProfile,
    _golden_report,
    calibrate_case,
)
from rsi_eda.block.sanity import (
    ProcessResult,
    SanityCandidate,
    SanityCheck,
    run_sanity,
)
from rsi_eda.block.script import ScriptIndex, parse_script
from rsi_eda.block.verify import (
    BlockContext,
    BlockDrcEvidence,
    BlockParent,
    BlockVerification,
    verify_block,
)
from rsi_eda.drs.formal_adapter import (
    HARD_ITEMS,
    SIDES,
    AdapterGrant,
    AdapterMaterials,
    DrcReport,
    MaterialFile,
    StageName,
    require_tool_access,
    resolved_roots,
    verify_materials,
)
from rsi_eda.drs.formal_model import FormalDesign, valid_pair_id
from rsi_eda.drs.formal_runtime import FormalSideSpec
from rsi_eda.gates.g2 import Policy
from rsi_eda.repair.block_backend import (
    BLOCK5_ROUTES,
    RouteRequirement,
    booked_sanity,
    install_checks,
    route_check,
    run_drc,
)
from rsi_eda.runtime.budget import (
    BudgetExhausted,
    Charge,
    Ledger,
    Permit,
    reserve,
)

_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_CONTAINER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
_LAYOUT_WRITE = re.compile(r"layout\.write\(\"[^\"]*\"\)")

ISOLATION_FLAGS: tuple[str, ...] = (
    "--pull",
    "never",
    "--platform",
    "linux/amd64",
    "--network",
    "none",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--tmpfs",
    "/tmp:rw,nosuid,nodev,noexec,size=64m",
    "-e",
    "HOME=/tmp",
    "-e",
    "QT_QPA_PLATFORM=offscreen",
    "-e",
    "PYTHONDONTWRITEBYTECODE=1",
)


class GatewayError(ValueError):
    """A fail-closed real-gateway, evidence or executor problem."""


@dataclass(frozen=True)
class GatewayLimits:
    """Frozen per-operation wall limits in seconds; no retry is attempted."""

    drc_seconds: float = 600.0
    sanity_seconds: float = 600.0
    render_seconds: float = 300.0
    probe_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name in ("drc_seconds", "sanity_seconds", "render_seconds",
                     "probe_seconds"):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value <= 0):
                raise ValueError(f"{name} must be a finite positive number")


@dataclass(frozen=True)
class CandidateFiles:
    """One prepared final candidate script/GDS pair from the executor."""

    script: Path
    gds: Path


@dataclass(frozen=True)
class GatewayConfig:
    """Frozen policy, catalog, accounting scopes and limits for a gateway.

    ``ledger``/``charge`` cover the formal pair boundaries; D11 calibration
    uses the separate optional ``calibration_ledger``/``calibration_charge``
    (both or neither), never the pair ledger.
    """

    catalog: tuple[str, ...]
    policy: Policy
    ledger: Ledger
    charge: Charge
    limits: GatewayLimits = GatewayLimits()
    route_requirement: RouteRequirement = BLOCK5_ROUTES
    calibration_ledger: Ledger | None = None
    calibration_charge: Charge | None = None

    def validate(self) -> None:
        if (not isinstance(self.catalog, tuple) or not self.catalog
                or any(not isinstance(name, str) or not name.strip()
                       for name in self.catalog)
                or len(set(self.catalog)) != len(self.catalog)):
            raise ValueError("invalid frozen rule catalog")
        if not isinstance(self.policy, Policy):
            raise ValueError("invalid frozen G2 policy")
        if not isinstance(self.ledger, Ledger) or not isinstance(self.charge, Charge):
            raise ValueError("invalid accounting scope")
        if not isinstance(self.limits, GatewayLimits):
            raise ValueError("invalid gateway limits")
        if not isinstance(self.route_requirement, RouteRequirement):
            raise ValueError("invalid route requirement")
        if ((self.calibration_ledger is None)
                != (self.calibration_charge is None)):
            raise ValueError("calibration accounting needs ledger and charge")
        if (self.calibration_ledger is not None
                and not isinstance(self.calibration_ledger, Ledger)):
            raise ValueError("invalid calibration ledger")
        if (self.calibration_charge is not None
                and not isinstance(self.calibration_charge, Charge)):
            raise ValueError("invalid calibration charge")
        if (self.calibration_ledger is not None
                and self.calibration_ledger is self.ledger):
            raise ValueError("calibration ledger must be separate from pair ledger")


@dataclass(frozen=True)
class _StageEvidence:
    official: OfficialReport
    report_path: Path
    report_sha256: str
    gds_path: Path
    gds_sha256: str
    script_path: Path
    script_sha256: str
    verification_id: str
    parent: BlockParent


@dataclass(frozen=True)
class _PendingSanity:
    permit: Permit
    spec: FormalSideSpec


class ToolExecutor(Protocol):
    """Explicit external executor.  Nothing here is run at import/construction."""

    def probe_install(self, phase: str, request: FormalSideSpec,
                      timeout: float) -> Installation: ...

    def read_bytes(self, path: Path) -> bytes: ...

    def load_parser(self, path: Path, sha256: str) -> ReportParser: ...

    def prepare_candidate(self, request: FormalSideSpec, action: str,
                          assets: AssetSet, source_script: Path,
                          out_dir: Path, timeout: float) -> CandidateFiles: ...

    def render(self, script: Path, gds: Path, timeout: float) -> RenderOutcome: ...

    def start_drc(self, gds: Path, out_dir: Path, timeout: float | None
                  ) -> Callable[[], tuple[Path, int]]: ...

    def start_sanity(self, command: tuple[str, ...], timeout: float | None
                     ) -> Callable[[], ProcessResult]: ...


def _named(exc: BaseException) -> str:
    try:
        message = str(exc)
    except BaseException:
        message = ""
    return f"{type(exc).__name__}: {message}"


def _cap_timeout(timeout: float | None, limit: float) -> float:
    if timeout is None:
        return limit
    if not math.isfinite(timeout) or timeout <= 0:
        raise TimeoutError("deadline exhausted")
    return min(timeout, limit)


def _digest_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _positions(official: OfficialReport) -> tuple[tuple[str, str, int], ...]:
    rows: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for item in official.positions:
        if (not isinstance(item, tuple) or len(item) != 3
                or not isinstance(item[0], str) or not item[0].strip()
                or not isinstance(item[1], str) or not item[1].strip()
                or type(item[2]) is not int or item[2] < 1):
            raise GatewayError("invalid normalized position")
        key = (item[0], item[1])
        if key in seen:
            raise GatewayError("duplicate normalized position")
        seen.add(key)
        rows.append(item)
    return tuple(sorted(rows))


def _command_value(command: tuple[str, ...], key: str) -> str:
    prefix = key + "="
    values = [item[len(prefix):] for item in command if item.startswith(prefix)]
    if len(values) != 1 or not values[0]:
        raise GatewayError(f"missing {key} in sanity command")
    return values[0]


def _parser_methods(parser: object) -> bool:
    names = ("parse_lyrpt", "build_drc_json", "apply_dot_to_polygon_lookup",
             "dedupe_violations", "_violation_dedupe_key")
    return all(callable(getattr(parser, name, None)) for name in names)


def _baseline_official(assets: AssetSet, parser: ReportParser) -> OfficialReport:
    golden = assets.entries.get("drc_report")
    if (golden is None or golden.sha256 is None
            or not _is_digest_value(golden.sha256)
            or not golden.path.is_file()):
        raise GatewayError("missing official golden report")
    counts, positions, rules, error = _golden_report(golden.path, parser)
    if error:
        raise GatewayError("official golden report: " + error)
    rows = tuple(sorted((rule, key, mult)
                        for (rule, key), mult in positions.items()))
    counts_map = MappingProxyType({str(key): int(value)
                                   for key, value in counts.items()})
    return OfficialReport(
        "OK", "", assets.case, rules, counts_map, counts_map, sum(counts.values()),
        0, 0, rows, (), golden.sha256, str(golden.path))


def _is_digest_value(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


class _ExecutorBlockRuntime:
    """BlockRuntime shim over the explicit executor for R99 ``run_drc``."""

    def __init__(self, executor: ToolExecutor, limits: GatewayLimits) -> None:
        self._executor = executor
        self._limits = limits

    def render(self, script: Path, gds: Path) -> tuple[int, str]:
        outcome = self._executor.render(script, gds, self._limits.render_seconds)
        if not isinstance(outcome, RenderOutcome):
            raise ValueError("invalid render outcome")
        return (outcome.exit_code, outcome.log)

    def start_drc(self, gds: Path, out_dir: Path, timeout: float | None
                  ) -> Callable[[], tuple[Path, int]]:
        return self._executor.start_drc(
            gds, out_dir, _cap_timeout(timeout, self._limits.drc_seconds))

    def start_sanity(self, command: tuple[str, ...], timeout: float | None
                     ) -> Callable[[], ProcessResult]:
        return self._executor.start_sanity(
            command, _cap_timeout(timeout, self._limits.sanity_seconds))


class FormalToolGateway:
    """Real ToolGateway implementation bound to frozen materials and grant."""

    def __init__(self, executor: ToolExecutor, grant: AdapterGrant,
                 materials: AdapterMaterials, config: GatewayConfig) -> None:
        roots = resolved_roots(grant.allowed_roots)
        self._roots = roots
        self._executor = executor
        self._grant = grant
        self._materials = materials
        config.validate()
        self._config = config
        verify_materials(materials, roots)
        self._used: set[tuple[str, str]] = set()
        self._specs: dict[str, FormalSideSpec] = {}
        self._installs: dict[str, dict[str, Installation]] = {}
        self._parsers: dict[str, ReportParser] = {}
        self._scripts: dict[str, tuple[str, ScriptIndex]] = {}
        self._reference_index: ScriptIndex | None = None
        self._routes: dict[str, RouteCheck] = {}
        self._sanity: dict[str, SanityCheck] = {}
        self._pending_sanity: dict[str, _PendingSanity] = {}
        self._baseline: dict[str, OfficialReport] = {}
        self._stages: dict[tuple[str, str], _StageEvidence] = {}
        self._reports: dict[tuple[str, str], DrcReport] = {}
        self._calibration_seq = 0
        self._calibration_attempted = False

    # -------------------------------------------------------------- authorization

    def _authorize(self, tool: str) -> None:
        require_tool_access(self._grant, tool)
        verify_materials(self._materials, self._roots)

    def _store_spec(self, request: FormalSideSpec) -> FormalSideSpec:
        if not isinstance(request, FormalSideSpec):
            raise GatewayError("invalid side request")
        if request.side not in SIDES:
            raise GatewayError("invalid side")
        if not valid_pair_id(request.pair_id):
            raise GatewayError("unsafe pair id")
        if not isinstance(request.design, FormalDesign):
            raise GatewayError("invalid formal design")
        existing = self._specs.get(request.side)
        if existing is None:
            self._specs[request.side] = request
        elif existing != request:
            raise GatewayError("side request changed")
        return request

    def _once(self, side: str, tool: str) -> None:
        key = (side, tool)
        if key in self._used:
            raise GatewayError(f"duplicate {tool} for side {side}; no retry")
        self._used.add(key)

    def _derived_dir(self, name: str, label: str, *, must_not_exist: bool = True
                     ) -> Path:
        if "/" in name or "\\" in name or ".." in name or not name.strip():
            raise GatewayError(f"unsafe {label} name")
        workdir = self._materials.workdir
        path = workdir / name
        if path.resolve() != path:
            raise GatewayError(f"{label} escapes workdir")
        if not path.is_relative_to(workdir):
            raise GatewayError(f"{label} escapes workdir")
        if not any(path == root or path.is_relative_to(root) for root in self._roots):
            raise GatewayError(f"{label} outside frozen roots")
        if must_not_exist and (path.exists() or path.is_symlink()):
            raise GatewayError(f"{label} already exists")
        if path.is_symlink():
            raise GatewayError(f"{label} is a symlink")
        return path

    def _asset(self, name: str) -> Asset:
        asset = self._materials.assets.entries.get(name)
        if asset is None or asset.sha256 is None:
            raise GatewayError(f"missing frozen asset: {name}")
        if not _is_digest_value(asset.sha256):
            raise GatewayError(f"invalid frozen asset digest: {name}")
        return asset

    def _asset_bytes(self, name: str) -> tuple[Asset, bytes]:
        asset = self._asset(name)
        try:
            data = self._executor.read_bytes(asset.path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read {name} failed: {_named(exc)}") from exc
        if not isinstance(data, (bytes, bytearray)):
            raise GatewayError(f"invalid bytes for {name}")
        data = bytes(data)
        if _digest_bytes(data) != asset.sha256:
            raise GatewayError(f"frozen asset digest changed: {name}")
        return asset, data

    def _read_checked(self, file: MaterialFile, label: str) -> bytes:
        try:
            data = self._executor.read_bytes(file.path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read {label} failed: {_named(exc)}") from exc
        if not isinstance(data, (bytes, bytearray)):
            raise GatewayError(f"invalid bytes for {label}")
        data = bytes(data)
        if _digest_bytes(data) != file.sha256:
            raise GatewayError(f"{label} digest changed")
        return data

    # --------------------------------------------------------------- protocol API

    def measure_install(self, phase: str, request: FormalSideSpec) -> Installation:
        if phase not in ("before", "after"):
            raise GatewayError("invalid install phase")
        tool = f"install_{phase}"
        self._authorize(tool)
        self._store_spec(request)
        side = request.side
        if phase == "after" and "before" not in self._installs.get(side, {}):
            raise GatewayError("missing before installation")
        self._once(side, tool)
        try:
            measured = self._executor.probe_install(
                phase, request, self._config.limits.probe_seconds)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"install {phase} probe failed: {_named(exc)}") from exc
        if not isinstance(measured, Installation):
            raise GatewayError("invalid installation probe")
        profile = InstallProfile(
            expected=self._materials.expected_install,
            measured={f"{SYSTEM_NAME}:{phase}": measured})
        check = check_install(self._materials.assets, profile, SYSTEM_NAME, phase)
        if not check.valid:
            detail = "; ".join(check.issues) or "not valid"
            raise GatewayError(f"install {phase}: {detail}")
        self._installs.setdefault(side, {})[phase] = measured
        if phase == "before":
            problem = install_problem((check,))
            if problem:
                raise GatewayError("install before: " + problem)
        else:
            before = self._installs[side]["before"]
            checks = install_checks(
                self._materials.assets, self._materials.expected_install,
                {f"{SYSTEM_NAME}:before": before,
                 f"{SYSTEM_NAME}:after": measured})
            problem = install_problem(checks)
            if problem:
                raise GatewayError("install after: " + problem)
        return measured

    def register_routes(self, request: FormalSideSpec
                        ) -> tuple[RouteLayout, RouteLayout, Extraction]:
        self._authorize("route")
        self._store_spec(request)
        side = request.side
        self._once(side, "route")
        _, reference_bytes = self._asset_bytes("layout_script")
        candidate_bytes = self._read_checked(self._materials.scripts[side],
                                             f"script {side}")
        try:
            reference_text = reference_bytes.decode("utf-8")
            candidate_text = candidate_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GatewayError(f"layout script decode failed: {exc}") from exc
        reference_index = parse_script(reference_text)
        candidate_index = parse_script(candidate_text)
        if not reference_index.supported or not candidate_index.supported:
            raise GatewayError("unsupported layout script")
        check = route_check(reference_index, candidate_index,
                            self._config.route_requirement)
        if check.status != "PASSED":
            raise GatewayError(f"route {check.status}: {check.reason}")
        self._reference_index = reference_index
        self._scripts[side] = (candidate_text, candidate_index)
        self._routes[side] = check
        extraction = self._config.route_requirement.extraction()
        return (route_layout(reference_index), route_layout(candidate_index),
                extraction)

    def report_parser(self, request: FormalSideSpec) -> ReportParser:
        self._authorize("normalize")
        self._store_spec(request)
        side = request.side
        self._once(side, "normalize")
        asset = self._materials.assets.entries.get("process_klayout_reports")
        if asset is None or asset.sha256 is None:
            raise GatewayError("missing frozen report parser asset")
        try:
            parser = self._executor.load_parser(asset.path, asset.sha256)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"parser load failed: {_named(exc)}") from exc
        if not _parser_methods(parser):
            raise GatewayError("invalid report parser")
        self._parsers[side] = parser
        return parser

    def sanity_run(self, command: tuple[str, ...]) -> ProcessResult:
        self._authorize("sanity")
        if (not isinstance(command, tuple) or len(command) < 6
                or any(not isinstance(item, str) for item in command)):
            raise GatewayError("invalid sanity command")
        gds_value = _command_value(command, "modified_gds_path")
        script_value = _command_value(command, "modified_script_path")
        matches = [side for side in SIDES
                   if Path(gds_value) == self._materials.gds[side].path
                   and Path(script_value) == self._materials.scripts[side].path]
        if len(matches) != 1:
            raise GatewayError("unexpected sanity candidate paths")
        side = matches[0]
        spec = self._specs.get(side)
        if spec is None:
            raise GatewayError("unknown sanity request side")
        out_dir = self._materials.workdir / f"sanity-{spec.pair_id}-{side}"
        self._validate_sanity_output(out_dir, spec, side)
        self._once(side, "sanity")
        sanity_asset = self._asset("sanity_check")
        gds_asset = self._asset("gds")
        script_asset = self._asset("layout_script")
        expected = (
            "klayout", "-b", "-r", str(sanity_asset.path),
            "-rd", f"original_gds_path={gds_asset.path}",
            "-rd", f"modified_gds_path={self._materials.gds[side].path}",
            "-rd", f"original_script_path={script_asset.path}",
            "-rd", f"modified_script_path={self._materials.scripts[side].path}",
            "-rd", "design_type=block",
            "-rd", f"sanity_json_out={out_dir / 'sanity.json'}",
        )
        if command != expected:
            raise GatewayError("unexpected sanity command")
        charge = replace(
            self._config.charge, resource="sanity", purpose="sanity",
            event_id=(
                f"{self._config.charge.event_id}.{spec.pair_id}.{side}"
                ".initial.sanity"),
            input_digest=self._materials.gds[side].sha256,
            pair_id=spec.pair_id, arm=side)
        try:
            permit = reserve(self._config.ledger, charge)
        except BudgetExhausted as exc:
            raise GatewayError(f"sanity not booked: {exc}") from exc
        try:
            handle = permit.start(
                lambda timeout: self._executor.start_sanity(
                    command,
                    _cap_timeout(timeout, self._config.limits.sanity_seconds)))
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"sanity launch failed: {_named(exc)}") from exc
        try:
            result = handle()
        except BaseException as exc:
            self._fail_permit(permit, _named(exc))
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"sanity failed: {_named(exc)}") from exc
        if (not isinstance(result, ProcessResult) or type(result.exit_code) is not int
                or not isinstance(result.log, str)):
            self._fail_permit(permit, "invalid sanity process result")
            raise GatewayError("invalid sanity process result")
        self._pending_sanity[side] = _PendingSanity(permit, spec)
        return result

    def _validate_sanity_output(self, out_dir: Path, spec: FormalSideSpec,
                                side: str) -> None:
        workdir = self._materials.workdir
        expected = workdir / f"sanity-{spec.pair_id}-{side}"
        if out_dir != expected or out_dir.resolve() != out_dir:
            raise GatewayError("unexpected sanity output path")
        if out_dir.is_symlink() or not out_dir.is_dir():
            raise GatewayError("missing or unsafe sanity output directory")
        if not any(out_dir.is_relative_to(root) for root in self._roots):
            raise GatewayError("sanity output outside frozen roots")
        json_path = out_dir / "sanity.json"
        if json_path.exists() or json_path.is_symlink():
            raise GatewayError("sanity output already exists")

    def _fail_permit(self, permit: Permit, reason: str) -> None:
        try:
            permit.fail(reason)
        except RuntimeError:
            pass

    def sanity_checked(self, request: FormalSideSpec, check: SanityCheck) -> None:
        """Optional adapter hook: settle the pending sanity permit with D09 result."""
        if (not isinstance(request, FormalSideSpec) or request.side not in SIDES
                or not isinstance(check, SanityCheck)):
            raise GatewayError("invalid sanity check")
        pending = self._pending_sanity.pop(request.side, None)
        if pending is None:
            raise GatewayError("sanity check was not booked")
        if pending.spec.pair_id != request.pair_id or pending.spec != request:
            self._fail_permit(pending.permit, "sanity request mismatch")
            raise GatewayError("sanity request mismatch")
        self._sanity[request.side] = check
        if check.status == "PASSED" and not check.reason:
            try:
                pending.permit.complete()
            except BudgetExhausted as exc:
                self._sanity.pop(request.side, None)
                raise GatewayError(f"sanity time exhausted: {exc}") from exc
        else:
            self._fail_permit(pending.permit, check.reason or check.status)

    def sanity_failed(self, request: FormalSideSpec, reason: str) -> None:
        """Optional adapter hook: fail a started sanity permit on D09 errors."""
        if not isinstance(request, FormalSideSpec) or request.side not in SIDES:
            return
        pending = self._pending_sanity.pop(request.side, None)
        if pending is None:
            return
        text = reason.strip() if isinstance(reason, str) and reason.strip() else (
            "sanity failed before result")
        self._fail_permit(pending.permit, text)

    def _require_prepared(self, side: str
                          ) -> tuple[ReportParser, SanityCheck, RouteCheck,
                                     tuple[InstallCheck, ...], ScriptIndex]:
        pending = self._pending_sanity.pop(side, None)
        if pending is not None:
            self._fail_permit(pending.permit, "sanity result was not observed")
            raise GatewayError("sanity result was not observed")
        parser = self._parsers.get(side)
        if parser is None:
            raise GatewayError("missing report parser for side")
        sanity = self._sanity.get(side)
        if sanity is None:
            raise GatewayError("missing sanity evidence for side")
        routes = self._routes.get(side)
        if routes is None:
            raise GatewayError("missing route evidence for side")
        if side not in self._scripts:
            raise GatewayError("missing prepared script for side")
        installs = self._installs.get(side, {})
        before = installs.get("before")
        after = installs.get("after")
        if before is None or after is None:
            raise GatewayError("missing installation probes for side")
        checks = install_checks(
            self._materials.assets, self._materials.expected_install,
            {f"{SYSTEM_NAME}:before": before, f"{SYSTEM_NAME}:after": after})
        problem = install_problem(checks)
        if problem:
            raise GatewayError("install checks: " + problem)
        return parser, sanity, routes, checks, self._scripts[side][1]

    def _baseline_for(self, side: str, parser: ReportParser) -> OfficialReport:
        cached = self._baseline.get(side)
        if cached is not None:
            return cached
        official = _baseline_official(self._materials.assets, parser)
        self._baseline[side] = official
        return official

    def _execute_drc(self, request: FormalSideSpec, side: str, stage: StageName,
                     gds_path: Path, gds_sha256: str, out_dir: Path) -> Path:
        charge = replace(
            self._config.charge, resource="drc", purpose="formal",
            event_id=f"{self._config.charge.event_id}.{request.pair_id}.{side}.{stage}.drc",
            input_digest=gds_sha256, pair_id=request.pair_id, arm=side)
        try:
            permit = reserve(self._config.ledger, charge)
        except BudgetExhausted as exc:
            raise GatewayError(f"drc not booked: {exc}") from exc
        runtime = _ExecutorBlockRuntime(self._executor, self._config.limits)
        try:
            report_path = run_drc(runtime, permit, gds_path, out_dir)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"drc {stage} failed: {_named(exc)}") from exc
        if report_path != out_dir / "report.lyrpt":
            raise GatewayError("unexpected DRC report path")
        if report_path.is_symlink() or not report_path.is_file():
            raise GatewayError("missing DRC report")
        if not any(report_path.resolve().is_relative_to(root) for root in self._roots):
            raise GatewayError("DRC report outside frozen roots")
        try:
            report_bytes = self._executor.read_bytes(report_path)
            after_bytes = self._executor.read_bytes(gds_path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read DRC evidence failed: {_named(exc)}") from exc
        if not isinstance(report_bytes, (bytes, bytearray)) or not isinstance(
                after_bytes, (bytes, bytearray)):
            raise GatewayError("invalid DRC evidence bytes")
        if _digest_bytes(bytes(after_bytes)) != gds_sha256:
            raise GatewayError("DRC input GDS changed")
        if not bytes(report_bytes):
            raise GatewayError("empty DRC report")
        return report_path

    def drc_report(self, request: FormalSideSpec, stage: StageName,
                   action: str) -> DrcReport:
        if stage not in ("initial", "final"):
            raise GatewayError("invalid DRC stage")
        tool = "initial_drc" if stage == "initial" else "final_drc"
        self._authorize(tool)
        self._store_spec(request)
        side = request.side
        if stage == "initial":
            if action != "":
                raise GatewayError("initial action must be empty")
            self._once(side, "initial_drc")
            return self._initial_drc(request)
        if action != request.action or action != request.design.action:
            raise GatewayError("registered action mismatch")
        if (side, "initial") not in self._stages:
            raise GatewayError("missing initial stage")
        self._once(side, "final_drc")
        return self._final_drc(request, action)

    def _drc_from_d10(self, result: BlockVerification, official: OfficialReport,
                      request: FormalSideSpec, gds_sha256: str,
                      deck_sha256: str) -> DrcReport:
        """Map verified D10 evidence to DrcReport.

        Markers come from D08 positions, deck digest from frozen assets/D10
        binding, hard items/status from D10.  ``rule_bundle``/``unit``/
        ``measure`` are the registered ``FormalDesign`` definition values
        (not parsed from raw DRC XML); the adapter cross-checks them against
        the same frozen design.  D10's ``policy.verdict`` is diagnostic only
        and is not consumed here; formal G2 is recomputed by the adapter.
        """
        v = result.verification
        if v.status != "VERIFIED" or v.hard_status is None or not result.hard_items:
            detail = v.reason or "missing hard checks"
            raise GatewayError(f"D10 verification {v.status}: {detail}")
        if v.hard_status not in ("PASSED", "REJECTED", "UNVERIFIED"):
            raise GatewayError(f"D10 hard status {v.hard_status}")
        items = tuple((name, state, tuple(details))
                      for name, state, details in result.hard_items)
        if tuple(name for name, _, _ in items) != HARD_ITEMS:
            raise GatewayError("D10 hard items do not cover 4.2.1")
        markers = _positions(official)
        non_passed = [
            f"{name}: {', '.join(details) if details else state}"
            for name, state, details in items if state != "PASSED"
        ]
        reason = "" if v.hard_status == "PASSED" else (
            result.reason or "; ".join(non_passed)
            or f"hard checks {v.hard_status}")
        return DrcReport(
            gds_sha256=gds_sha256, report_sha256=official.raw_sha256,
            hard_status=v.hard_status, markers=markers, hard_items=items,
            rule_bundle=request.design.rule_bundle, unit=request.design.unit,
            measure=request.design.measure, deck_sha256=deck_sha256,
            confounded=False, reason=reason,
            target_rule=request.design.target_rule, window=request.design.window)

    def _deck_asset(self) -> Asset:
        return self._asset("deck")

    def _initial_drc(self, request: FormalSideSpec) -> DrcReport:
        side = request.side
        parser, sanity, routes, installs, _ = self._require_prepared(side)
        script_file = self._materials.scripts[side]
        gds_file = self._materials.gds[side]
        report_file = self._materials.reports[side]
        deck_sha = self._deck_asset().sha256
        assert deck_sha is not None
        out_dir = self._derived_dir(f"drc-initial-{request.pair_id}-{side}",
                                    "DRC output")
        report_path = self._execute_drc(request, side, "initial", gds_file.path,
                                        gds_file.sha256, out_dir)
        try:
            report_bytes = self._executor.read_bytes(report_path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read DRC report failed: {_named(exc)}") from exc
        if not isinstance(report_bytes, (bytes, bytearray)):
            raise GatewayError("invalid DRC report bytes")
        report_sha = _digest_bytes(bytes(report_bytes))
        if not self._materials.dynamic_reports and report_sha != report_file.sha256:
            raise GatewayError("initial report digest differs from frozen report")
        official = normalize_block(report_path, script_file.path,
                                   self._materials.case, parser)
        if official.status != "OK":
            raise GatewayError(f"normalize {official.status}: {official.reason}")
        if official.raw_sha256 != report_sha or official.case != self._materials.case:
            raise GatewayError("normalized report binding mismatch")
        if self._materials.dynamic_reports:
            # Seal the generated initial report after D08 and before D10.
            if report_file.sha256 != "":
                raise GatewayError("dynamic initial report digest prefilled")
            if report_file.path.exists() or report_file.path.is_symlink():
                raise GatewayError("dynamic initial report destination exists")
            try:
                with report_file.path.open("xb") as stream:
                    stream.write(bytes(report_bytes))
            except OSError as exc:
                raise GatewayError(f"seal initial report failed: {exc}") from exc
            if _digest_bytes(report_file.path.read_bytes()) != report_sha:
                raise GatewayError("sealed initial report digest mismatch")
        baseline = self._baseline_for(side, parser)
        assets = self._materials.assets
        original_gds = self._asset("gds").sha256
        original_script = self._asset("layout_script").sha256
        if original_gds is None or original_script is None:
            raise GatewayError("missing original gds or script digest")
        parent = BlockParent(
            digest=original_gds, gds_sha256=original_gds,
            script_sha256=original_script,
            verification_id=f"gw-{request.pair_id}-{side}-opening",
            report=baseline)
        verification_id = f"gw-{request.pair_id}-{side}-initial"
        candidate = BlockCandidate(
            status="LOCKED", reason="", parent_digest=original_gds,
            revision="initial", script_path=str(script_file.path),
            script_sha256=script_file.sha256, gds_path=str(gds_file.path),
            gds_sha256=gds_file.sha256, differences=(), readback=None)
        context = BlockContext(
            assets=assets, installs=installs,
            drc=BlockDrcEvidence(
                verification_id=verification_id, status="VERIFIED",
                gds_sha256=gds_file.sha256, deck_sha256=deck_sha,
                report_path=str(report_path), report_sha256=report_sha),
            official=official, sanity=sanity, routes=routes,
            policy=self._config.policy, catalog=self._config.catalog,
            ledger=self._config.ledger,
            extraction=self._config.route_requirement.extraction())
        result = verify_block(parent, candidate, context)
        report = self._drc_from_d10(result, official, request, gds_file.sha256,
                                    deck_sha)
        self._stages[side, "initial"] = _StageEvidence(
            official=official, report_path=report_path, report_sha256=report_sha,
            gds_path=gds_file.path, gds_sha256=gds_file.sha256,
            script_path=script_file.path, script_sha256=script_file.sha256,
            verification_id=verification_id,
            parent=BlockParent(
                digest=gds_file.sha256, gds_sha256=gds_file.sha256,
                script_sha256=script_file.sha256,
                verification_id=verification_id, report=official))
        self._reports[side, "initial"] = report
        return report

    def _final_drc(self, request: FormalSideSpec, action: str) -> DrcReport:
        side = request.side
        parser, _, _, installs, _ = self._require_prepared(side)
        initial = self._stages[side, "initial"]
        deck_sha = self._deck_asset().sha256
        assert deck_sha is not None
        cand_dir = self._derived_dir(f"candidate-{request.pair_id}-{side}",
                                     "candidate output")
        try:
            files = self._executor.prepare_candidate(
                request, action, self._materials.assets,
                self._materials.scripts[side].path, cand_dir,
                self._config.limits.render_seconds)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"candidate prep failed: {_named(exc)}") from exc
        if not isinstance(files, CandidateFiles):
            raise GatewayError("invalid candidate files")
        script_path = self._candidate_path(files.script, cand_dir, "script")
        gds_path = self._candidate_path(files.gds, cand_dir, "gds")
        try:
            script_bytes = self._executor.read_bytes(script_path)
            gds_bytes = self._executor.read_bytes(gds_path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read candidate failed: {_named(exc)}") from exc
        if (not isinstance(script_bytes, (bytes, bytearray))
                or not isinstance(gds_bytes, (bytes, bytearray))):
            raise GatewayError("invalid candidate bytes")
        script_sha = _digest_bytes(bytes(script_bytes))
        gds_sha = _digest_bytes(bytes(gds_bytes))
        if not script_sha or not gds_sha:
            raise GatewayError("missing candidate digests")
        try:
            candidate_text = bytes(script_bytes).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GatewayError(f"candidate script decode failed: {exc}") from exc
        candidate_index = parse_script(candidate_text)
        if not candidate_index.supported:
            raise GatewayError("unsupported candidate script")
        if gds_sha == initial.gds_sha256:
            raise GatewayError("final GDS digest did not change")
        parent_index = self._scripts[side][1]
        routes = route_check(parent_index, candidate_index,
                             self._config.route_requirement)
        sanity_out = self._derived_dir(
            f"final-sanity-{request.pair_id}-{side}", "final sanity output")
        base_charge = replace(self._config.charge, pair_id=request.pair_id,
                              arm=side)
        outcome = booked_sanity(
            self._config.ledger, base_charge,
            event_id=f"{self._config.charge.event_id}.{request.pair_id}.{side}.final.sanity",
            input_digest=gds_sha,
            call=lambda start: run_sanity(
                self._materials.assets, SanityCandidate(script_path, gds_path),
                sanity_out,
                run=lambda command: start(
                    lambda timeout: self._executor.start_sanity(
                        command,
                        _cap_timeout(timeout,
                                     self._config.limits.sanity_seconds)))))
        if outcome.check is None or outcome.problem:
            raise GatewayError("final sanity: " + (outcome.problem or "missing check"))
        sanity = outcome.check
        out_dir = self._derived_dir(f"drc-final-{request.pair_id}-{side}",
                                    "DRC output")
        report_path = self._execute_drc(request, side, "final", gds_path, gds_sha,
                                        out_dir)
        try:
            report_bytes = self._executor.read_bytes(report_path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"read DRC report failed: {_named(exc)}") from exc
        if not isinstance(report_bytes, (bytes, bytearray)):
            raise GatewayError("invalid DRC report bytes")
        report_sha = _digest_bytes(bytes(report_bytes))
        if report_sha == initial.report_sha256:
            raise GatewayError("final report digest did not change")
        official = normalize_block(report_path, script_path,
                                   self._materials.case, parser)
        if official.status != "OK":
            raise GatewayError(f"normalize {official.status}: {official.reason}")
        if official.raw_sha256 != report_sha or official.case != self._materials.case:
            raise GatewayError("normalized report binding mismatch")
        verification_id = f"gw-{request.pair_id}-{side}-final"
        parent = initial.parent
        candidate = BlockCandidate(
            status="LOCKED", reason="", parent_digest=parent.digest,
            revision=action, script_path=str(script_path),
            script_sha256=script_sha, gds_path=str(gds_path),
            gds_sha256=gds_sha, differences=(), readback=None)
        context = BlockContext(
            assets=self._materials.assets, installs=installs,
            drc=BlockDrcEvidence(
                verification_id=verification_id, status="VERIFIED",
                gds_sha256=gds_sha, deck_sha256=deck_sha,
                report_path=str(report_path), report_sha256=report_sha),
            official=official, sanity=sanity, routes=routes,
            policy=self._config.policy, catalog=self._config.catalog,
            ledger=self._config.ledger,
            extraction=self._config.route_requirement.extraction())
        result = verify_block(parent, candidate, context)
        report = self._drc_from_d10(result, official, request, gds_sha, deck_sha)
        self._stages[side, "final"] = _StageEvidence(
            official=official, report_path=report_path, report_sha256=report_sha,
            gds_path=gds_path, gds_sha256=gds_sha, script_path=script_path,
            script_sha256=script_sha, verification_id=verification_id,
            parent=BlockParent(
                digest=gds_sha, gds_sha256=gds_sha,
                script_sha256=script_sha, verification_id=verification_id,
                report=official))
        self._reports[side, "final"] = report
        return report

    def _candidate_path(self, path: object, out_dir: Path, label: str) -> Path:
        if not isinstance(path, Path) or not path.is_absolute():
            raise GatewayError(f"candidate {label} must be absolute")
        if path.is_symlink():
            raise GatewayError(f"candidate {label} must not be a symlink")
        if path.resolve() != path:
            raise GatewayError(f"candidate {label} must be a resolved path")
        if not path.is_relative_to(out_dir):
            raise GatewayError(f"candidate {label} escapes candidate output")
        if not any(path.is_relative_to(root) for root in self._roots):
            raise GatewayError(f"candidate {label} outside frozen roots")
        if not path.is_file():
            raise GatewayError(f"candidate {label} missing")
        return path

    # --------------------------------------------------------------- calibration

    def calibrate(self, workdir: Path, required_rules: Sequence[str]) -> Calibration:
        """Run D11 ``calibrate_case`` with executor-backed DRC/render/sanity.

        Calibration is one separate preflight attempt: it is refused on a
        second call, uses the independent ``calibration_ledger`` (never the
        pair ledger) for its two DRCs and one sanity launch, is bounded by
        ``GatewayLimits`` and has no retry.  Render is not a runtime Ledger
        resource and is bounded by its single attempt/timeout.
        """
        for tool in ("route", "normalize", "sanity", "initial_drc"):
            require_tool_access(self._grant, tool)
        verify_materials(self._materials, self._roots)
        if (not isinstance(required_rules, Sequence)
                or isinstance(required_rules, (str, bytes))
                or not required_rules
                or any(not isinstance(rule, str) or not rule.strip()
                       for rule in required_rules)):
            raise GatewayError("invalid calibration required rules")
        if not isinstance(workdir, Path) or not workdir.is_absolute():
            raise GatewayError("calibration workdir must be absolute")
        if workdir.resolve() != workdir:
            raise GatewayError("calibration workdir must be resolved")
        if not any(workdir == root or workdir.is_relative_to(root)
                   for root in self._roots):
            raise GatewayError("calibration workdir outside frozen roots")
        if workdir.exists() and not workdir.is_dir():
            raise GatewayError("calibration workdir must be a directory")
        if workdir.is_symlink():
            raise GatewayError("calibration workdir must not be a symlink")
        cal_ledger = self._config.calibration_ledger
        cal_charge = self._config.calibration_charge
        if cal_ledger is None or cal_charge is None:
            raise GatewayError("missing calibration accounting")
        if self._calibration_attempted:
            raise GatewayError("duplicate calibration; no retry")
        self._calibration_attempted = True
        assets = self._materials.assets
        parser_asset, _ = self._asset_bytes("process_klayout_reports")
        assert parser_asset.sha256 is not None
        try:
            parser = self._executor.load_parser(parser_asset.path,
                                                parser_asset.sha256)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise GatewayError(f"parser load failed: {_named(exc)}") from exc
        if not _parser_methods(parser):
            raise GatewayError("invalid report parser")
        _, script_bytes = self._asset_bytes("layout_script")
        try:
            script_text = script_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GatewayError(f"layout script decode failed: {exc}") from exc
        index = parse_script(script_text)
        if not index.supported or index.top_cell is None or index.dbu is None:
            raise GatewayError("unsupported layout script")
        deck = self._deck_asset()
        assert deck.sha256 is not None
        top_cell = index.top_cell
        dbu_nm = Decimal(str(index.dbu)) * 1000

        def next_drc_dir(gds: Path) -> tuple[Path, int]:
            self._calibration_seq += 1
            seq = self._calibration_seq
            stem = re.sub(r"[^A-Za-z0-9._-]", "_", gds.stem)
            name = f"cal-drc-{seq}-{stem}"
            return self._derived_dir(name, "calibration DRC output"), seq

        def drc(gds: Path, script: Path) -> RoundtripDrc:
            _ = script
            try:
                if not isinstance(gds, Path) or not gds.is_absolute():
                    return RoundtripDrc("UNVERIFIED", None, "unsafe calibration GDS")
                if gds.resolve() != gds or gds.is_symlink() or not gds.is_file():
                    return RoundtripDrc("UNVERIFIED", None, "missing calibration GDS")
                if not any(gds.is_relative_to(root) for root in self._roots):
                    return RoundtripDrc("UNVERIFIED", None,
                                        "calibration GDS outside roots")
                before = self._executor.read_bytes(gds)
                if not isinstance(before, (bytes, bytearray)):
                    return RoundtripDrc("UNVERIFIED", None, "invalid calibration GDS")
                gds_sha = _digest_bytes(bytes(before))
                out_dir, seq = next_drc_dir(gds)
                charge = replace(
                    cal_charge, resource="drc", purpose="calibration",
                    event_id=f"{cal_charge.event_id}.{seq}.drc",
                    input_digest=gds_sha)
                try:
                    permit = reserve(cal_ledger, charge)
                except BudgetExhausted as exc:
                    return RoundtripDrc(
                        "UNVERIFIED", None, f"calibration drc not booked: {exc}")
                runtime = _ExecutorBlockRuntime(self._executor, self._config.limits)
                try:
                    report_path = run_drc(runtime, permit, gds, out_dir)
                except BaseException as exc:
                    if not isinstance(exc, Exception):
                        raise
                    return RoundtripDrc(
                        "UNVERIFIED", None, f"calibration drc: {_named(exc)}")
                after = self._executor.read_bytes(gds)
                if (not isinstance(after, (bytes, bytearray))
                        or _digest_bytes(bytes(after)) != gds_sha):
                    return RoundtripDrc("UNVERIFIED", None,
                                        "calibration GDS changed")
                if (report_path != out_dir / "report.lyrpt"
                        or report_path.is_symlink() or not report_path.is_file()):
                    return RoundtripDrc("UNVERIFIED", None,
                                        "calibration drc report missing")
                return RoundtripDrc("VERIFIED", report_path, "")
            except Exception as exc:
                return RoundtripDrc("UNVERIFIED", None, _named(exc))

        def render(script: Path, gds: Path) -> RenderOutcome:
            try:
                outcome = self._executor.render(
                    script, gds, self._config.limits.render_seconds)
            except Exception as exc:
                return RenderOutcome(1, _named(exc))
            if not isinstance(outcome, RenderOutcome):
                return RenderOutcome(1, "invalid render outcome")
            return outcome

        def sanity_runner(command: tuple[str, ...]) -> ProcessResult:
            charge = replace(
                cal_charge, resource="sanity", purpose="calibration",
                event_id=f"{cal_charge.event_id}.sanity", input_digest=None)
            try:
                permit = reserve(cal_ledger, charge)
            except BudgetExhausted as exc:
                return ProcessResult(254, f"calibration sanity not booked: {exc}")
            try:
                handle = permit.start(
                    lambda timeout: self._executor.start_sanity(
                        command,
                        _cap_timeout(timeout, self._config.limits.sanity_seconds)))
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                return ProcessResult(254, _named(exc))
            try:
                result = handle()
            except BaseException as exc:
                self._fail_permit(permit, _named(exc))
                if not isinstance(exc, Exception):
                    raise
                return ProcessResult(254, _named(exc))
            if (not isinstance(result, ProcessResult)
                    or type(result.exit_code) is not int
                    or not isinstance(result.log, str)):
                self._fail_permit(permit, "invalid sanity process result")
                return ProcessResult(254, "invalid sanity process result")
            if result.exit_code == 0:
                try:
                    permit.complete()
                except BudgetExhausted as exc:
                    return ProcessResult(
                        254, f"calibration sanity time exhausted: {exc}")
            else:
                self._fail_permit(permit, f"sanity exit {result.exit_code}")
            return result

        profile = RoundtripProfile(
            case=assets.case, top_cell=top_cell, dbu_nm=dbu_nm,
            deck_sha256=deck.sha256, parser=parser, workdir=workdir,
            drc=drc, render=render, sanity_runner=sanity_runner)
        return calibrate_case(
            assets, profile, RoundtripPolicy(required_rules=tuple(required_rules)))


# ---------------------------------------------------------------- real executor

_DEFAULT_CPUS = 2
_DEFAULT_MEMORY = 2 * 1024 ** 3
_GUEST_PATH = re.compile(r"/[A-Za-z0-9._/-]+")
_RELATIVE_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")


def _guest_path_ok(value: object) -> bool:
    if not isinstance(value, str) or not _GUEST_PATH.fullmatch(value):
        return False
    parts = value.split("/")[1:]
    return bool(parts) and all(part not in ("", ".", "..") for part in parts)


def container_create_args(
    *, docker: str, name: str, image_digest: str, command: tuple[str, ...],
    mounts: Sequence[tuple[Path, str, bool]], uid: int, gid: int,
    cpus: int = _DEFAULT_CPUS, memory_bytes: int = _DEFAULT_MEMORY,
) -> list[str]:
    """Build one fixed-image, network-none, read-only container create command."""
    if not _IMAGE_DIGEST.fullmatch(image_digest):
        raise ValueError("a fixed sha256 image digest is required")
    if not _CONTAINER_NAME.fullmatch(name):
        raise ValueError("invalid container name")
    if (not command or any(not isinstance(item, str) for item in command)
            or not command[0].strip()):
        raise ValueError("invalid container command")
    if type(cpus) is not int or cpus < 1 or type(memory_bytes) is not int or memory_bytes < 1:
        raise ValueError("invalid container limits")
    if (type(uid) is not int or uid < 0 or type(gid) is not int or gid < 0):
        raise ValueError("invalid container user")
    args: list[str] = [
        docker, "create", "--name", name, *ISOLATION_FLAGS,
        "--user", f"{uid}:{gid}", "--cpus", str(cpus),
        "--memory", str(memory_bytes), "--memory-swap", str(memory_bytes),
        "--pids-limit", "128",
        "--label", f"rsi-gw.owner={name}",
    ]
    seen: set[str] = set()
    for source, destination, writable in mounts:
        if (not isinstance(source, Path) or not source.is_absolute()
                or not _guest_path_ok(destination) or destination in seen
                or "," in str(source) or "\n" in str(source)
                or type(writable) is not bool):
            raise ValueError("invalid container mount")
        seen.add(destination)
        rule = f"type=bind,src={source},dst={destination}"
        if not writable:
            rule += ",readonly"
        args.extend(["--mount", rule])
    args.extend(["--entrypoint", command[0], image_digest, *command[1:]])
    return args


def probe_shell_script(deck_relative: str) -> str:
    """The fixed installation probe run inside the approved image."""
    if (not isinstance(deck_relative, str)
            or not _RELATIVE_SAFE.fullmatch(deck_relative)
            or ".." in deck_relative.split("/")
            or "//" in deck_relative):
        raise ValueError("invalid deck relative path")
    return (
        "klayout -v\n"
        "python3 -c 'import platform,shapely,networkx,lxml.etree; "
        "print(platform.python_version()); print(shapely.__version__); "
        'print(networkx.__version__); print(".".join(map(str,lxml.etree.LXML_VERSION)))'
        "'\n"
        f"sha256sum /benchmark/{deck_relative}"
    )


def drc_command(deck_guest: str, gds_guest: str, report_guest: str
                ) -> tuple[str, ...]:
    """The frozen KLayout batch DRC command used inside the container."""
    for value, label in ((deck_guest, "deck"), (gds_guest, "gds"),
                         (report_guest, "report")):
        if not _guest_path_ok(value):
            raise ValueError(f"invalid {label} guest path")
    return ("klayout", "-b", "-r", deck_guest, "-rd", f"in_gds={gds_guest}",
            "-rd", f"report_file={report_guest}")


def sanity_command(
    *, original_gds: str, modified_gds: str, original_script: str,
    modified_script: str, output_json: str = "/out/sanity.json",
    script: str = "/benchmark/evaluator/sanity_check.py",
) -> tuple[str, ...]:
    """The frozen KLayout sanity command used inside the container."""
    for value, label in (
            (original_gds, "original gds"), (modified_gds, "modified gds"),
            (original_script, "original script"),
            (modified_script, "modified script"),
            (output_json, "sanity output"), (script, "sanity script")):
        if not _guest_path_ok(value):
            raise ValueError(f"invalid {label} guest path")
    return (
        "klayout", "-b", "-r", script,
        "-rd", f"original_gds_path={original_gds}",
        "-rd", f"modified_gds_path={modified_gds}",
        "-rd", f"original_script_path={original_script}",
        "-rd", f"modified_script_path={modified_script}",
        "-rd", "design_type=block",
        "-rd", f"sanity_json_out={output_json}",
    )


def validate_container_inspection(
    data: object, *, container: str, image_digest: str,
    command: tuple[str, ...], mounts: Sequence[tuple[Path, str, bool]],
    uid: int, gid: int, cpus: int = _DEFAULT_CPUS,
    memory_bytes: int = _DEFAULT_MEMORY, name: str | None = None,
) -> dict[str, object]:
    """Validate one docker inspect record against frozen container parameters."""
    if (not isinstance(data, list) or len(data) != 1
            or not isinstance(data[0], dict)):
        raise ValueError("invalid container inspection")
    item = cast(dict[str, object], data[0])
    config, host = item.get("Config"), item.get("HostConfig")
    if (item.get("Id") != container or item.get("Image") != image_digest
            or item.get("Path") != command[0]
            or item.get("Args") != list(command[1:])):
        raise ValueError("container identity or command mismatch")
    if name is not None and item.get("Name") != "/" + name:
        raise ValueError("wrong container name")
    if (not isinstance(config, dict) or config.get("User") != f"{uid}:{gid}"
            or not isinstance(host, dict)):
        raise ValueError("container user mismatch")
    security = host.get("SecurityOpt")
    if (host.get("NetworkMode") != "none"
            or host.get("ReadonlyRootfs") is not True
            or host.get("CapDrop") != ["ALL"]
            or host.get("Privileged") is not False
            or not isinstance(security, list) or len(security) != 1
            or security[0] not in ("no-new-privileges",
                                   "no-new-privileges:true")
            or host.get("NanoCpus") != cpus * 1_000_000_000
            or host.get("Memory") != memory_bytes
            or host.get("MemorySwap") != memory_bytes
            or host.get("PidsLimit") != 128):
        raise ValueError("container isolation or limits mismatch")
    observed_mounts = item.get("Mounts")
    expected = {(str(source), destination, writable)
                for source, destination, writable in mounts}
    if (not isinstance(observed_mounts, list)
            or len(observed_mounts) != len(expected)):
        raise ValueError("container mount mismatch")
    observed: set[tuple[str, str, bool]] = set()
    for mount in observed_mounts:
        if (not isinstance(mount, dict) or mount.get("Type") != "bind"
                or not isinstance(mount.get("Source"), str)
                or not isinstance(mount.get("Destination"), str)
                or type(mount.get("RW")) is not bool):
            raise ValueError("invalid container mount")
        observed.add((cast(str, mount["Source"]),
                      cast(str, mount["Destination"]),
                      cast(bool, mount["RW"])))
    if observed != expected:
        raise ValueError("container mount mismatch")
    return item


def validate_container_state(data: object, client_code: int) -> int:
    """Read the daemon-reported container exit code and cross-check the client."""
    if not isinstance(data, dict):
        raise ValueError("invalid container state")
    started = data.get("StartedAt")
    exit_code = data.get("ExitCode")
    if (data.get("Status") != "exited" or data.get("Running") is not False
            or data.get("Dead") is not False or data.get("OOMKilled") is not False
            or data.get("Error") not in ("", None)
            or not isinstance(started, str) or not started
            or started.startswith("0001-")
            or type(exit_code) is not int
            or type(client_code) is not int):
        raise ValueError("container did not exit cleanly")
    if client_code != 0 and client_code != exit_code:
        raise RuntimeError("docker client exit disagrees with container state")
    return exit_code


class _ModuleParser:
    """Adapter for a frozen evaluator module exposing ReportParser functions."""

    def __init__(self, module: Any) -> None:
        self._module = module

    def _call(self, name: str, *args: Any) -> Any:
        function = getattr(self._module, name, None)
        if not callable(function):
            raise ValueError(f"missing parser function: {name}")
        return function(*args)

    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        return cast(dict[str, Any], self._call("parse_lyrpt", path))

    def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                       design_type: str) -> dict[str, Any]:
        return cast(dict[str, Any],
                    self._call("build_drc_json", parsed, case_name, design_type))

    def apply_dot_to_polygon_lookup(self, data: dict[str, Any],
                                    layout_script_path: str) -> int:
        return int(self._call("apply_dot_to_polygon_lookup", data,
                              layout_script_path))

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        return int(self._call("dedupe_violations", data))

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        return str(self._call("_violation_dedupe_key", violation))


class RealToolExecutor:
    """Concrete Docker/KLayout executor.  Nothing runs at import/construction.

    ``image_digest`` is the frozen Docker image ID (``sha256:`` + 64 hex);
    each container resolves ``image_tag`` with ``docker image inspect`` and
    requires the resolved ID to equal that frozen value.  The frozen parser
    module is loaded in the host process by ``importlib`` after its digest is
    checked (no container isolation or host import time limit; documented as a
    real-stage boundary).
    """

    def __init__(
        self, *, bench: Path, root: Path, case: str, image_tag: str,
        image_digest: str, allowed_roots: tuple[Path, ...],
        docker: str = "docker", uid: int | None = None, gid: int | None = None,
        timeout_seconds: float = 900.0,
        candidate_plan: Callable[[FormalSideSpec, str],
                                 tuple[tuple[EditPermit, ...], BlockDraft]]
        | None = None,
    ) -> None:
        if not _IMAGE_DIGEST.fullmatch(image_digest):
            raise ValueError("a fixed sha256 image digest is required")
        if not isinstance(image_tag, str) or not image_tag.strip():
            raise ValueError("missing image tag")
        if not isinstance(case, str) or not case.strip():
            raise ValueError("missing case name")
        if not isinstance(docker, str) or not docker.strip():
            raise ValueError("missing docker executable")
        if type(timeout_seconds) not in (int, float) or not math.isfinite(
                timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("invalid timeout")
        if (not isinstance(allowed_roots, tuple) or not allowed_roots):
            raise ValueError("invalid allowed roots")
        roots: list[Path] = []
        for item in allowed_roots:
            if (not isinstance(item, Path) or not item.is_absolute()
                    or item.resolve() != item):
                raise ValueError("allowed roots must be absolute resolved paths")
            roots.append(item)
        for value, label in ((bench, "bench"), (root, "work root")):
            if (not isinstance(value, Path) or not value.is_absolute()
                    or value.resolve() != value):
                raise ValueError(f"{label} must be a resolved absolute path")
        if bench == root or root.is_relative_to(bench) or bench.is_relative_to(root):
            raise ValueError("bench and work root must be disjoint")
        if not any(bench == item or bench.is_relative_to(item) for item in roots):
            raise ValueError("bench outside allowed roots")
        if not any(root == item or root.is_relative_to(item) for item in roots):
            raise ValueError("work root outside allowed roots")
        actual_uid = os.getuid() if uid is None else uid
        actual_gid = os.getgid() if gid is None else gid
        if (type(actual_uid) is not int or actual_uid < 0
                or type(actual_gid) is not int or actual_gid < 0):
            raise ValueError("invalid container user")
        self.bench = bench
        self.root = root
        self.case = case
        self.image_tag = image_tag
        self.image_digest = image_digest
        self.allowed_roots = tuple(roots)
        self.docker = docker
        self.uid = actual_uid
        self.gid = actual_gid
        self.timeout_seconds = float(timeout_seconds)
        self.candidate_plan = candidate_plan
        self._run_counter = 0

    # -- path validation -------------------------------------------------------

    def _validate_path(self, path: Path, label: str) -> Path:
        if not isinstance(path, Path) or not path.is_absolute():
            raise ValueError(f"{label} must be absolute")
        if path.is_symlink():
            raise ValueError(f"{label} must not be a symlink")
        resolved = path.resolve()
        if resolved != path:
            raise ValueError(f"{label} must be a resolved path")
        if not any(path == root or path.is_relative_to(root)
                   for root in self.allowed_roots):
            raise ValueError(f"{label} outside allowed roots")
        return path

    def _validate_file(self, path: Path, label: str) -> Path:
        self._validate_path(path, label)
        if not path.is_file():
            raise ValueError(f"{label} missing")
        return path

    def _validate_dir(self, path: Path, label: str, *,
                      must_not_exist: bool = False) -> Path:
        self._validate_path(path, label)
        if must_not_exist and path.exists():
            raise ValueError(f"{label} already exists")
        if path.exists() and not path.is_dir():
            raise ValueError(f"{label} must be a directory")
        return path

    # -- container runner ------------------------------------------------------

    def _bounded_timeout(self, timeout: float | None) -> float:
        if timeout is None:
            return self.timeout_seconds
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or timeout <= 0):
            raise TimeoutError("deadline exhausted")
        return min(float(timeout), self.timeout_seconds)

    def _cleanup_by_name(self, name: str) -> None:
        try:
            found = subprocess.run(
                [self.docker, "inspect", "--format", "{{.Id}}", name],
                capture_output=True, text=True, timeout=5)
            candidate = found.stdout.strip()
            if found.returncode == 0 and _CONTAINER_ID.fullmatch(candidate):
                subprocess.run([self.docker, "rm", "--force", candidate],
                               capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _run_container(self, step: str, command: tuple[str, ...],
                       mounts: Sequence[tuple[Path, str, bool]],
                       timeout: float | None) -> tuple[int, str]:
        timeout = self._bounded_timeout(timeout)
        if not command:
            raise ValueError("missing container command")
        for source, _, writable in mounts:
            path = self._validate_path(source, "mount source")
            if writable and (path == self.bench or path.is_relative_to(self.bench)
                             or self.bench.is_relative_to(path)):
                raise ValueError("writable mount overlaps frozen bench")
        self._run_counter += 1
        safe_step = re.sub(r"[^A-Za-z0-9_.-]", "-", step)
        name = f"rsi-gw-{safe_step}-{self._run_counter}-{uuid.uuid4().hex[:12]}"
        create = container_create_args(
            docker=self.docker, name=name, image_digest=self.image_digest,
            command=command, mounts=mounts, uid=self.uid, gid=self.gid)
        deadline = time.monotonic() + timeout

        def remaining(cap: float | None = None) -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("container deadline exhausted")
            return left if cap is None else min(left, cap)

        def cleanup_deadline() -> float:
            left = deadline - time.monotonic()
            return left if left > 0 else 5.0

        container: str | None = None
        try:
            try:
                image = subprocess.run(
                    [self.docker, "image", "inspect", "--format", "{{.Id}}",
                     self.image_tag], capture_output=True, text=True,
                    timeout=remaining())
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("docker image inspect timeout") from exc
            if image.returncode != 0 or image.stdout.strip() != self.image_digest:
                raise RuntimeError("fixed container image digest mismatch")
            try:
                created = subprocess.run(
                    create, capture_output=True, text=True, timeout=remaining())
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("docker create timeout") from exc
            if created.returncode != 0:
                raise RuntimeError(
                    f"docker create failed: {created.stderr.strip()}")
            candidate = created.stdout.strip()
            if not _CONTAINER_ID.fullmatch(candidate):
                raise ValueError("invalid container identity")
            container = candidate
            try:
                inspected = subprocess.run(
                    [self.docker, "inspect", container],
                    capture_output=True, text=True, timeout=remaining(5.0))
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("docker inspect timeout") from exc
            if inspected.returncode != 0:
                raise RuntimeError(
                    f"docker inspect failed: {inspected.stderr.strip()}")
            try:
                data: object = json.loads(inspected.stdout)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid container inspection") from exc
            validate_container_inspection(
                data, container=container, image_digest=self.image_digest,
                command=command, mounts=mounts, uid=self.uid, gid=self.gid,
                name=name)
            process = subprocess.Popen(
                [self.docker, "start", "--attach", container],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True)
            try:
                left = remaining()
            except TimeoutError:
                process.kill()
                process.communicate()
                raise
            try:
                output, _ = process.communicate(timeout=left)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise TimeoutError("container timeout") from None
            except BaseException:
                process.kill()
                process.communicate()
                raise
            try:
                state = subprocess.run(
                    [self.docker, "inspect", "--format", "{{json .State}}",
                     container], capture_output=True, text=True,
                    timeout=cleanup_deadline())
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("docker state inspect timeout") from exc
            if state.returncode != 0:
                raise RuntimeError(
                    f"docker state inspect failed: {state.stderr.strip()}")
            try:
                detail: object = json.loads(state.stdout)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid container state") from exc
            exit_code = validate_container_state(detail, process.returncode)
            return exit_code, output or ""
        finally:
            if container is None:
                self._cleanup_by_name(name)
            else:
                try:
                    subprocess.run([self.docker, "rm", "--force", container],
                                   capture_output=True, timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass

    # -- ToolExecutor ----------------------------------------------------------

    def probe_install(self, phase: str, request: FormalSideSpec,
                      timeout: float) -> Installation:
        _ = request
        if phase not in ("before", "after"):
            raise ValueError("invalid probe phase")
        deck_relative = "testcase/asap7/asap7.lydrc"
        code, answer = self._run_container(
            f"probe-{phase}", ("/bin/sh", "-ec", probe_shell_script(deck_relative)),
            [(self.bench, "/benchmark", False)], timeout)
        lines = answer.strip().splitlines()
        if (code != 0 or len(lines) != 6 or not lines[0].startswith("KLayout ")
                or not re.fullmatch(
                    r"[0-9a-f]{64} +/benchmark/" + re.escape(deck_relative),
                    lines[5])):
            raise ValueError("invalid installation probe output")
        return Installation(
            self.image_tag, self.image_digest, lines[0].removeprefix("KLayout "),
            lines[1], (("lxml", lines[4]), ("networkx", lines[3]),
                       ("shapely", lines[2])),
            str(self.bench), str(self.bench), lines[5].split()[0], True, True)

    def read_bytes(self, path: Path) -> bytes:
        self._validate_file(path, "read path")
        return path.read_bytes()

    def load_parser(self, path: Path, sha256_digest: str) -> ReportParser:
        self._validate_file(path, "parser path")
        data = path.read_bytes()
        if _digest_bytes(data) != sha256_digest:
            raise ValueError("parser digest mismatch")
        spec = importlib.util.spec_from_file_location(
            f"rsi_frozen_parser_{sha256_digest[:12]}", str(path))
        if spec is None or spec.loader is None:
            raise ValueError("cannot load frozen parser")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidate = _ModuleParser(module)
        if _parser_methods(candidate):
            return candidate
        for name in ("parser", "PARSER", "ReportParser"):
            value = getattr(module, name, None)
            if isinstance(value, type):
                try:
                    value = value()
                except TypeError:
                    continue
            if _parser_methods(value):
                return cast(ReportParser, value)
        raise ValueError("invalid frozen parser module")

    def render(self, script: Path, gds: Path, timeout: float) -> RenderOutcome:
        self._validate_file(script, "render script")
        self._validate_path(gds, "render gds")
        if gds.exists() or gds.is_symlink():
            raise ValueError("render output already exists")
        if not gds.parent.is_dir():
            raise ValueError("render output directory missing")
        source = script.read_text(encoding="utf-8")
        if len(_LAYOUT_WRITE.findall(source)) != 1:
            raise ValueError("expected one layout.write statement")
        runtime_script = gds.parent / "layout.container.py"
        if runtime_script.exists() or runtime_script.is_symlink():
            raise ValueError("runtime script already exists")
        rewritten = _LAYOUT_WRITE.sub(
            f"layout.write({json.dumps('/out/' + gds.name)})", source)
        runtime_script.write_text(rewritten, encoding="utf-8")
        try:
            code, log = self._run_container(
                "render", ("klayout", "-b", "-r", "/input/layout.py"),
                [(runtime_script, "/input/layout.py", False),
                 (gds.parent, "/out", True)], timeout)
        finally:
            try:
                runtime_script.unlink()
            except OSError:
                pass
        if code == 0 and (gds.is_symlink() or not gds.is_file()):
            raise ValueError("render output missing")
        return RenderOutcome(code, log)

    def prepare_candidate(self, request: FormalSideSpec, action: str,
                          assets: AssetSet, source_script: Path,
                          out_dir: Path, timeout: float) -> CandidateFiles:
        if self.candidate_plan is None:
            raise PermissionError("missing frozen action plan for candidate")
        self._validate_dir(out_dir, "candidate output", must_not_exist=True)
        self._validate_file(source_script, "source script")
        if not math.isfinite(timeout) or timeout <= 0:
            raise TimeoutError("deadline exhausted")
        source_bytes = source_script.read_bytes()
        source_text = source_bytes.decode("utf-8")
        index = parse_script(source_text)
        if not index.supported:
            raise ValueError("unsupported source script")
        permits, draft = self.candidate_plan(request, action)
        entries = dict(assets.entries)
        entries["layout_script"] = Asset(
            "layout_script", source_script, _digest_bytes(source_bytes))
        side_assets = AssetSet(assets.root, assets.case, MappingProxyType(entries),
                               assets.missing)
        deadline = time.monotonic() + timeout

        def render(script: Path, gds: Path) -> RenderOutcome:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("candidate render deadline")
            return self.render(script, gds, left)

        candidate = materialize_block(
            side_assets, index, permits, draft, out_dir, render=render)
        if (candidate.status != "LOCKED" or candidate.script_path is None
                or candidate.gds_path is None):
            raise ValueError("candidate refused: " + candidate.reason)
        return CandidateFiles(Path(candidate.script_path),
                              Path(candidate.gds_path))

    def start_drc(self, gds: Path, out_dir: Path, timeout: float | None
                  ) -> Callable[[], tuple[Path, int]]:
        self._validate_file(gds, "DRC GDS")
        self._validate_dir(out_dir, "DRC output", must_not_exist=True)
        deck_relative = "testcase/asap7/asap7.lydrc"
        deck = self.bench / deck_relative
        self._validate_file(deck, "DRC deck")
        mounts = [(self.bench, "/benchmark", False),
                  (gds, "/input/input.gds", False), (out_dir, "/out", True)]
        command = drc_command(f"/benchmark/{deck_relative}",
                              "/input/input.gds", "/out/report.lyrpt")
        report = out_dir / "report.lyrpt"
        before = _digest_bytes(gds.read_bytes())

        def wait() -> tuple[Path, int]:
            out_dir.mkdir(parents=True, exist_ok=False)
            code, _log = self._run_container("drc", command, mounts, timeout)
            if _digest_bytes(gds.read_bytes()) != before:
                raise ValueError("DRC input GDS changed")
            return report, code

        return wait

    def start_sanity(self, command: tuple[str, ...], timeout: float | None
                     ) -> Callable[[], ProcessResult]:
        if (not isinstance(command, tuple) or len(command) < 4
                or any(not isinstance(item, str) for item in command)):
            raise ValueError("invalid sanity command")
        if command[0:3] != ("klayout", "-b", "-r"):
            raise ValueError("unexpected sanity command")
        script_path = Path(command[3])
        self._validate_file(script_path, "sanity script")
        if script_path != self.bench / "evaluator/sanity_check.py":
            raise ValueError("unexpected sanity command")
        keys = ("original_gds_path", "modified_gds_path",
                "original_script_path", "modified_script_path",
                "sanity_json_out")
        values: dict[str, str] = {}
        for item in command:
            for key in keys:
                prefix = key + "="
                if item.startswith(prefix):
                    if key in values:
                        raise ValueError("duplicate sanity command value")
                    values[key] = item[len(prefix):]
        if set(values) != set(keys):
            raise ValueError("incomplete sanity command")
        expected = (
            "klayout", "-b", "-r", str(script_path),
            "-rd", f"original_gds_path={values['original_gds_path']}",
            "-rd", f"modified_gds_path={values['modified_gds_path']}",
            "-rd", f"original_script_path={values['original_script_path']}",
            "-rd", f"modified_script_path={values['modified_script_path']}",
            "-rd", "design_type=block",
            "-rd", f"sanity_json_out={values['sanity_json_out']}",
        )
        if command != expected:
            raise ValueError("unexpected sanity command")
        output = Path(values["sanity_json_out"])
        if output.name != "sanity.json":
            raise ValueError("unexpected sanity output")
        out_dir = output.parent
        self._validate_dir(out_dir, "sanity output")
        if output.is_symlink() or output.exists():
            raise ValueError("sanity output already exists")
        mounts = [(self.bench, "/benchmark", False)]
        guest_values: dict[str, str] = {}
        for key in ("original_gds_path", "modified_gds_path",
                    "original_script_path", "modified_script_path"):
            path = Path(values[key])
            self._validate_file(path, key)
            if path == self.bench or path.is_relative_to(self.bench):
                guest = "/benchmark/" + path.relative_to(self.bench).as_posix()
            else:
                guest = "/input/" + path.name
                mounts.append((path, guest, False))
            guest_values[key] = guest
        mounts.append((out_dir, "/out", True))
        guest_script = "/benchmark/" + script_path.relative_to(self.bench).as_posix()
        guest_command = sanity_command(
            original_gds=guest_values["original_gds_path"],
            modified_gds=guest_values["modified_gds_path"],
            original_script=guest_values["original_script_path"],
            modified_script=guest_values["modified_script_path"],
            script=guest_script)

        def wait() -> ProcessResult:
            code, log = self._run_container(
                "sanity", guest_command, mounts, timeout)
            return ProcessResult(code, log)

        return wait
