"""Real-component formal adapter with an explicit ToolGateway and frozen grant.

Every external effect (KLayout, docker/worker, subprocesses, DRC) is delegated
to an injected ``ToolGateway``; there is no real gateway implementation here
and no tool is started at import or construction.  Offline tests inject a
recording fake gateway.  The adapter itself only reads frozen material files
to verify their pinned digests and feeds the D08/D09 pure components.

The adapter maps accepted main-line pure components to formal boundaries:

* D02 ``block/environment.py:check_install``/``install_problem``
* D07 ``block/connectivity.py:compare_routes``
* D08 ``block/normalize.py:normalize_block`` (positions bound to DRC markers)
* D09 ``block/sanity.py:run_sanity``
* G2 ``gates/g2.py:judge`` with the six section 4.2.1 hard-check items
* DRC evidence arrives as typed ``DrcReport`` records from the gateway

Not executed here: D10 ``block/verify.py``, D11 ``block/roundtrip.py``, R99 and
``physical/full_drc.py``.  The gateway must run the real hard checks and return
the six section 4.2.1 items plus the rule bundle, unit, measure and deck
digest, and must normalize VIA rule names to the ``VIA`` prefix.  Install,
route and normalize digests returned during preparation are only checked for
shape/equality by ``formal_run``; sealing them into the index stays a real
stage boundary.  Budget and time limits are not enforced by this adapter.

Authorization fails closed before any gateway call: a missing or altered
frozen ``FormalManifest``, an authorization mismatch, a tool category missing
from the frozen allowlist, a material path outside the frozen roots, a changed
material digest or an unsafe derived output name raises before the gateway is
invoked.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol, cast

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import Asset, AssetSet
from rsi_eda.block.connectivity import Extraction, RouteLayout, compare_routes
from rsi_eda.block.environment import (
    InstallCheck,
    Installation,
    InstallProfile,
    check_install,
    install_problem,
)
from rsi_eda.block.normalize import OfficialReport, ReportParser, normalize_block
from rsi_eda.block.sanity import ProcessResult, SanityCandidate, run_sanity
from rsi_eda.drs.formal_model import (
    FormalManifest,
    is_digest,
    target_stage_outcome,
    valid_pair_id,
)
from rsi_eda.drs.formal_runtime import FormalSideSpec, FormalStageResult
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.memory.request import canonical_digest
from rsi_eda.runtime.binding import CheckStatus, MarkerFact, Verification

StageName = Literal["initial", "final"]
SIDES: tuple[Literal["C", "T"], Literal["C", "T"]] = ("C", "T")
_STATUSES = frozenset({"PASSED", "REJECTED", "UNVERIFIED", "INVALID"})
_HARD_STATES = ("PASSED", "REJECTED", "UNVERIFIED")
HARD_ITEMS = ("objects", "authorization", "protection", "reachability",
              "partitions", "no_shorts")
VIA_RULE = "VIA"


class FormalAdapterError(ValueError):
    """A fail-closed adapter, evidence or report problem."""


@dataclass(frozen=True)
class MaterialFile:
    """One frozen material file with the digest computed at freeze time."""

    path: Path
    sha256: str


@dataclass(frozen=True)
class DrcReport:
    """Raw DRC evidence returned by a gateway for one side and stage.

    ``hard_items`` must carry the six section 4.2.1 hard checks (names in
    ``HARD_ITEMS``) for every non-INVALID report.  ``rule_bundle``, ``unit``,
    ``measure`` and ``deck_sha256`` bind the report definition to the frozen
    design and deck.
    """

    gds_sha256: str
    report_sha256: str
    hard_status: str = "PASSED"
    markers: tuple[tuple[str, str, int], ...] = ()
    hard_items: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    rule_bundle: str = ""
    unit: str = ""
    measure: tuple[int, int] | None = None
    deck_sha256: str = ""
    confounded: bool = False
    reason: str = ""
    target_rule: str = ""
    window: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class AdapterGrant:
    """Frozen manifest and authorized roots; every gateway effect is checked."""

    manifest: FormalManifest | None
    authorization: str
    allowed_roots: tuple[Path, ...]


@dataclass(frozen=True)
class AdapterMaterials:
    """Frozen offline inputs for the adapter; every file is digest-pinned."""

    assets: AssetSet
    expected_install: Installation
    scripts: Mapping[str, MaterialFile]
    gds: Mapping[str, MaterialFile]
    reports: Mapping[str, MaterialFile]
    case: str
    workdir: Path
    targets: tuple[tuple[str, str], ...] = ()
    dynamic_reports: bool = False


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


def resolved_roots(allowed_roots: tuple[Path, ...]) -> tuple[Path, ...]:
    """Validate and resolve one frozen allowed-roots tuple."""
    if not isinstance(allowed_roots, tuple) or not allowed_roots:
        raise PermissionError("missing allowed roots")
    return tuple(_resolved_root(root) for root in allowed_roots)


def verify_materials(materials: AdapterMaterials, roots: tuple[Path, ...]) -> None:
    """Re-check every frozen material path, type and digest against pinned roots."""
    _verify_materials(materials, roots)


def _safe_pair_id(value: object) -> str:
    if not valid_pair_id(value):
        raise FormalAdapterError("unsafe pair id")
    assert isinstance(value, str)
    return value


def _digest(value: object, label: str) -> None:
    if not is_digest(value):
        raise FormalAdapterError(f"invalid {label} digest")


def _file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _check_markers(markers: object) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(markers, tuple):
        raise FormalAdapterError("invalid marker list")
    rows: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for item in markers:
        if (not isinstance(item, tuple) or len(item) != 3
                or not isinstance(item[0], str) or not item[0].strip()
                or not isinstance(item[1], str) or not item[1].strip()
                or type(item[2]) is not int or item[2] < 1):
            raise FormalAdapterError("invalid marker entry")
        key = (item[0], item[1])
        if key in seen:
            raise FormalAdapterError("duplicate marker entry")
        seen.add(key)
        rows.append((item[0], item[1], item[2]))
    return tuple(sorted(rows))


def _check_hard_items(items: object, hard_status: str
                      ) -> tuple[tuple[str, CheckStatus, tuple[str, ...]], ...]:
    if not isinstance(items, tuple):
        raise FormalAdapterError("invalid hard items")
    if hard_status == "INVALID" and not items:
        return ()
    rows: list[tuple[str, CheckStatus, tuple[str, ...]]] = []
    names: list[str] = []
    for item in items:
        if (not isinstance(item, tuple) or len(item) != 3
                or not isinstance(item[0], str) or not isinstance(item[1], str)
                or not isinstance(item[2], tuple)
                or any(not isinstance(detail, str) for detail in item[2])):
            raise FormalAdapterError("invalid hard item")
        if item[1] not in _HARD_STATES:
            raise FormalAdapterError("invalid hard item status")
        names.append(item[0])
        rows.append((item[0], cast(CheckStatus, item[1]), item[2]))
    if tuple(names) != HARD_ITEMS:
        raise FormalAdapterError("hard items must cover 4.2.1 checks")
    states = [state for _, state, _ in rows]
    if hard_status == "PASSED" and any(state != "PASSED" for state in states):
        raise FormalAdapterError("hard status contradicts items")
    if hard_status == "REJECTED" and ("REJECTED" not in states
                                      or "UNVERIFIED" in states):
        raise FormalAdapterError("hard status contradicts items")
    if hard_status == "UNVERIFIED" and "UNVERIFIED" not in states:
        raise FormalAdapterError("hard status contradicts items")
    return tuple(rows)


def _marker_texts(markers: tuple[tuple[str, str, int], ...]) -> tuple[str, ...]:
    return tuple(f"{rule}:{key}:{mult}" for rule, key, mult in markers)


def _check_material(file: object, roots: tuple[Path, ...], label: str
                    ) -> MaterialFile:
    if not isinstance(file, MaterialFile):
        raise PermissionError(f"invalid {label} material")
    path = file.path
    if not isinstance(path, Path) or not path.is_absolute():
        raise PermissionError(f"{label} must be absolute")
    if path.is_symlink():
        raise PermissionError(f"{label} must not be a symlink")
    if path.resolve() != path:
        raise PermissionError(f"{label} must be a resolved path")
    if not any(path == root or path.is_relative_to(root) for root in roots):
        raise PermissionError(f"{label} outside frozen roots")
    if not is_digest(file.sha256):
        raise PermissionError(f"{label} digest invalid")
    if not path.is_file():
        raise FormalAdapterError(f"{label} missing")
    if _file_digest(path) != file.sha256:
        raise FormalAdapterError(f"{label} digest changed")
    return file


def _check_asset(asset: object, missing: tuple[str, ...], roots: tuple[Path, ...],
                 label: str) -> None:
    if not isinstance(asset, Asset):
        raise PermissionError(f"invalid {label}")
    path = asset.path
    if not isinstance(path, Path) or not path.is_absolute():
        raise PermissionError(f"{label} must be absolute")
    if not any(path.resolve() == root or path.resolve().is_relative_to(root)
               for root in roots):
        raise PermissionError(f"{label} outside frozen roots")
    if asset.name in missing:
        if asset.sha256 is not None:
            raise PermissionError("missing asset must not carry a digest")
        return
    if not is_digest(asset.sha256):
        raise PermissionError(f"{label} digest invalid")
    if not path.is_file():
        raise FormalAdapterError(f"{label} missing")
    if _file_digest(path) != asset.sha256:
        raise FormalAdapterError(f"{label} digest changed")


def _check_dynamic_report(file: object, roots: tuple[Path, ...],
                          label: str) -> None:
    """Validate the frozen destination path for a not-yet-generated initial report."""
    if not isinstance(file, MaterialFile):
        raise PermissionError(f"invalid {label} material")
    if file.sha256 != "":
        raise PermissionError(f"{label} digest must not be prefilled")
    path = file.path
    if not isinstance(path, Path) or not path.is_absolute():
        raise PermissionError(f"{label} must be absolute")
    if path.is_symlink():
        raise PermissionError(f"{label} must not be a symlink")
    if path.resolve() != path:
        raise PermissionError(f"{label} must be a resolved path")
    if not any(path == root or path.is_relative_to(root) for root in roots):
        raise PermissionError(f"{label} outside frozen roots")
    if not path.parent.is_dir():
        raise PermissionError(f"{label} destination parent missing")
    if path.exists() and not path.is_file():
        raise PermissionError(f"{label} destination is not a regular file")


def _verify_materials(materials: AdapterMaterials,
                      roots: tuple[Path, ...]) -> None:
    if not isinstance(materials.case, str) or not materials.case.strip():
        raise PermissionError("missing adapter case")
    assets = materials.assets
    if not isinstance(assets, AssetSet) or assets.case != materials.case:
        raise PermissionError("adapter case differs from assets case")
    if not isinstance(assets.root, Path) or not assets.root.is_absolute():
        raise PermissionError("assets root must be absolute")
    if assets.root.resolve() != assets.root:
        raise PermissionError("assets root must be a resolved path")
    if not any(assets.root == root or assets.root.is_relative_to(root)
               for root in roots):
        raise PermissionError("assets root outside frozen roots")
    if not assets.root.is_dir():
        raise FormalAdapterError("assets root missing")
    if not isinstance(assets.missing, tuple) or any(
            not isinstance(name, str) for name in assets.missing):
        raise PermissionError("invalid missing assets")
    for entry in assets.entries.values():
        _check_asset(entry, assets.missing, roots, "asset path")
    deck = assets.entries.get("deck")
    if not isinstance(deck, Asset) or not is_digest(deck.sha256):
        raise PermissionError("deck asset digest missing")
    expected = materials.expected_install
    if not isinstance(expected, Installation):
        raise PermissionError("invalid expected installation")
    if expected.fixed_deck_sha256 != deck.sha256:
        raise PermissionError("expected deck digest mismatch")
    workdir = materials.workdir
    if not isinstance(workdir, Path) or not workdir.is_absolute():
        raise PermissionError("workdir must be absolute")
    if workdir.resolve() != workdir:
        raise PermissionError("workdir must be a resolved path")
    if not any(workdir == root or workdir.is_relative_to(root) for root in roots):
        raise PermissionError("workdir outside frozen roots")
    if workdir.exists() and not workdir.is_dir():
        raise PermissionError("workdir must be a directory")
    if not isinstance(materials.dynamic_reports, bool):
        raise PermissionError("invalid dynamic reports flag")
    for label, table in (("script", materials.scripts), ("gds", materials.gds)):
        if not isinstance(table, Mapping) or set(table) != set(SIDES):
            raise PermissionError(f"missing or extra {label} sides")
        for side in SIDES:
            _check_material(table[side], roots, f"{label} {side}")
    reports = materials.reports
    if not isinstance(reports, Mapping) or set(reports) != set(SIDES):
        raise PermissionError("missing or extra report sides")
    for side in SIDES:
        if materials.dynamic_reports:
            _check_dynamic_report(reports[side], roots, f"report {side}")
        else:
            _check_material(reports[side], roots, f"report {side}")
    targets = materials.targets
    if not isinstance(targets, tuple) or any(
            not isinstance(item, tuple) or len(item) != 2
            or not isinstance(item[0], str) or not item[0].strip()
            or not isinstance(item[1], str) or not item[1].strip()
            for item in targets):
        raise PermissionError("invalid adapter targets")


def _via_rule(rule: str) -> bool:
    return rule == VIA_RULE or rule.startswith(VIA_RULE + ".")


def _catalog(*groups: tuple[tuple[str, str, int], ...]) -> tuple[str, ...]:
    rules = sorted({rule for group in groups for rule, _, _ in group})
    return tuple(rules) if rules else ("SPACE",)


class FormalAdapter:
    """FormalRuntime implementation backed by a ToolGateway and pure components."""

    def __init__(self, gateway: ToolGateway, grant: AdapterGrant,
                 materials: AdapterMaterials) -> None:
        roots = resolved_roots(grant.allowed_roots)
        self._roots = roots
        self._gateway = gateway
        self._grant = grant
        self._materials = materials
        verify_materials(materials, roots)
        self._installs: dict[str, dict[str, Installation]] = {}
        self._identities: dict[str, str] = {}
        self._official: dict[str, OfficialReport] = {}
        self._reports: dict[tuple[str, str], DrcReport] = {}
        self._markers: dict[tuple[str, str], tuple[tuple[str, str, int], ...]] = {}
        self._hard: dict[tuple[str, str],
                         tuple[tuple[str, CheckStatus, tuple[str, ...]], ...]] = {}
        self._dynamic_report_sha: dict[str, str] = {}
        self._parsers: dict[str, ReportParser] = {}

    # ------------------------------------------------------------ authorization

    def _authorize(self, tool: str, request: FormalSideSpec) -> None:
        require_tool_access(self._grant, tool)
        if request.side not in SIDES:
            raise FormalAdapterError("invalid side")
        _safe_pair_id(request.pair_id)
        if self._materials.dynamic_reports:
            for side, sealed in self._dynamic_report_sha.items():
                path = self._materials.reports[side].path
                if (path.is_symlink() or not path.is_file()
                        or _file_digest(path) != sealed):
                    raise FormalAdapterError("dynamic initial report changed")
        _verify_materials(self._materials, self._roots)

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
            raise FormalAdapterError(
                "install before: " + (problem or "; ".join(check.issues)))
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
            raise FormalAdapterError(
                "install after: " + (problem or "; ".join(after.issues)))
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
        self._parsers[request.side] = parser
        raw = self._materials.reports[request.side]
        script = self._materials.scripts[request.side]
        if self._materials.dynamic_reports and not raw.path.exists():
            return canonical_digest({"deferred_initial_report": str(raw.path),
                                     "script": script.sha256,
                                     "case": self._materials.case})
        report = normalize_block(raw.path, script.path, self._materials.case, parser)
        if report.status != "OK":
            raise FormalAdapterError(f"normalize {report.status}: {report.reason}")
        if report.raw_sha256 != raw.sha256:
            raise FormalAdapterError("normalized raw digest mismatch")
        self._official[request.side] = report
        return canonical_digest({"status": report.status, "raw": report.raw_sha256,
                                 "positions": [list(item) for item in report.positions]})

    def sanity(self, request: FormalSideSpec) -> str:
        self._authorize("sanity", request)
        pair_id = _safe_pair_id(request.pair_id)
        workdir = self._materials.workdir
        out = workdir / f"sanity-{pair_id}-{request.side}"
        if out.is_symlink() or out.exists():
            raise FormalAdapterError("sanity output already exists")
        resolved = out.resolve()
        if resolved != out or not resolved.is_relative_to(workdir):
            raise FormalAdapterError("sanity output escapes workdir")
        if not any(resolved.is_relative_to(root) for root in self._roots):
            raise FormalAdapterError("sanity output outside frozen roots")
        candidate = SanityCandidate(self._materials.scripts[request.side].path,
                                    self._materials.gds[request.side].path)
        try:
            check = run_sanity(self._materials.assets, candidate, out,
                               run=self._gateway.sanity_run)
        except BaseException as exc:
            aborted = getattr(self._gateway, "sanity_failed", None)
            if callable(aborted):
                try:
                    aborted(request, f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
            raise
        observer = getattr(self._gateway, "sanity_checked", None)
        if callable(observer):
            observer(request, check)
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
        if type(report.confounded) is not bool or not isinstance(report.reason, str):
            raise FormalAdapterError("invalid DRC report fields")
        design = request.design
        if (report.rule_bundle != design.rule_bundle or report.unit != design.unit
                or report.measure != design.measure):
            raise FormalAdapterError("DRC report definition mismatch")
        deck = self._materials.assets.entries["deck"]
        if not is_digest(report.deck_sha256) or report.deck_sha256 != deck.sha256:
            raise FormalAdapterError("DRC report deck mismatch")
        if (report.target_rule != design.target_rule
                or report.window != design.window):
            raise FormalAdapterError("DRC target criterion mismatch")
        markers = _check_markers(report.markers)
        hard = _check_hard_items(report.hard_items, report.hard_status)
        self._reports[request.side, stage] = report
        self._markers[request.side, stage] = markers
        self._hard[request.side, stage] = hard
        return report

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        self._authorize("initial_drc", request)
        if not self._materials.dynamic_reports:
            official = self._official.get(request.side)
            if not isinstance(official, OfficialReport):
                raise FormalAdapterError("missing normalize evidence")
        else:
            official = None
            report_file = self._materials.reports[request.side]
            if report_file.path.exists() or report_file.path.is_symlink():
                raise FormalAdapterError("dynamic initial report already exists")
        report = self._report(request, "initial", "")
        materials = self._materials
        if materials.dynamic_reports:
            report_path = materials.reports[request.side].path
            if report_path.is_symlink() or not report_path.is_file():
                raise FormalAdapterError("dynamic initial report missing")
            if _file_digest(report_path) != report.report_sha256:
                raise FormalAdapterError("dynamic initial report digest mismatch")
            parser = self._parsers.get(request.side)
            if parser is None:
                raise FormalAdapterError("missing dynamic report parser evidence")
            script = materials.scripts[request.side]
            checked = normalize_block(report_path, script.path, materials.case,
                                      parser)
            if checked.status != "OK":
                raise FormalAdapterError(
                    f"dynamic normalize {checked.status}: {checked.reason}")
            if (checked.raw_sha256 != report.report_sha256
                    or checked.case != materials.case):
                raise FormalAdapterError(
                    "dynamic normalized report binding mismatch")
            if checked.positions != self._markers[request.side, "initial"]:
                raise FormalAdapterError(
                    "dynamic initial markers differ from normalized positions")
            self._official[request.side] = checked
            self._dynamic_report_sha[request.side] = report.report_sha256
            official = checked
        else:
            assert official is not None
            if report.report_sha256 != materials.reports[request.side].sha256:
                raise FormalAdapterError("initial report digest differs from frozen raw")
            if report.report_sha256 != official.raw_sha256:
                raise FormalAdapterError("initial report digest differs from normalize")
        if report.gds_sha256 != materials.gds[request.side].sha256:
            raise FormalAdapterError("initial GDS digest differs from frozen material")
        markers = self._markers[request.side, "initial"]
        if official is not None and markers != official.positions:
            raise FormalAdapterError("initial markers differ from normalized positions")
        if report.hard_status == "PASSED" and not report.reason:
            status = "ADMITTED"
        elif report.hard_status in ("PASSED", "UNVERIFIED", "INVALID"):
            status = "UNVERIFIED"
        else:
            status = "REJECTED"
        outcome, initial_count, _new, remaining = target_stage_outcome(
            request.design, None, markers)
        return FormalStageResult(
            request.side, "initial", status, report.report_sha256,
            report.gds_sha256, outcome=outcome,
            rule_bundle=report.rule_bundle, unit=report.unit,
            measure=report.measure, markers=_marker_texts(markers),
            confounded=report.confounded, reason=report.reason,
            target_rule=request.design.target_rule,
            initial_target_count=initial_count, target_new_count=0,
            target_remaining_count=remaining)

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        self._authorize("final_drc", request)
        if action != request.action or action != request.design.action:
            raise FormalAdapterError("registered action mismatch")
        if (not isinstance(initial, FormalStageResult) or initial.side != request.side
                or initial.stage != "initial"):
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
        if report.gds_sha256 == initial.gds_sha256:
            raise FormalAdapterError("final GDS digest did not change")
        markers = self._markers[request.side, "final"]
        prior_counts = {(rule, key): mult for rule, key, mult in prior}
        new_via = any(_via_rule(rule) and mult > prior_counts.get((rule, key), 0)
                      for rule, key, mult in markers)
        prior_texts = set(_marker_texts(prior))
        new_locations = tuple(sorted(
            text for text in _marker_texts(markers) if text not in prior_texts))
        if report.hard_status == "PASSED" and not report.reason:
            status = "REPORTED"
        elif report.hard_status == "REJECTED":
            status = "REJECTED"
        else:
            status = "UNVERIFIED"
        outcome, initial_count, new_count, remaining = target_stage_outcome(
            request.design, prior, markers)
        return FormalStageResult(
            request.side, "final", status, report.report_sha256, report.gds_sha256,
            action_digest=sha256(action.encode()).hexdigest(),
            hard_status=report.hard_status, outcome=outcome,
            rule_bundle=report.rule_bundle, unit=report.unit,
            measure=report.measure, markers=_marker_texts(markers), new_via=new_via,
            confounded=report.confounded, reason=report.reason,
            target_rule=request.design.target_rule,
            initial_target_count=initial_count, target_new_count=new_count,
            target_remaining_count=remaining, new_locations=new_locations)

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        self._authorize("g2", request)
        if (not isinstance(initial, FormalStageResult)
                or not isinstance(final, FormalStageResult)
                or initial.side != request.side or final.side != request.side
                or initial.stage != "initial" or final.stage != "final"):
            raise FormalAdapterError("invalid G2 stage binding")
        stored_initial = self._reports.get((request.side, "initial"))
        stored_final = self._reports.get((request.side, "final"))
        prior = self._markers.get((request.side, "initial"))
        current = self._markers.get((request.side, "final"))
        hard_items = self._hard.get((request.side, "final"))
        if (stored_initial is None or stored_final is None or prior is None
                or current is None or hard_items is None):
            raise FormalAdapterError("missing stored DRC reports for G2")
        expected_action = sha256(request.design.action.encode()).hexdigest()
        init_probe = target_stage_outcome(request.design, None, prior)
        final_probe = target_stage_outcome(request.design, prior, current)
        if (initial.status != "ADMITTED"
                or initial.report_digest != stored_initial.report_sha256
                or initial.gds_sha256 != stored_initial.gds_sha256
                or initial.outcome != init_probe[0]
                or initial.initial_target_count != init_probe[1]
                or initial.target_remaining_count != init_probe[3]
                or final.report_digest != stored_final.report_sha256
                or final.gds_sha256 != stored_final.gds_sha256
                or final.hard_status != stored_final.hard_status
                or final.outcome != final_probe[0]
                or final.initial_target_count != final_probe[1]
                or final.target_new_count != final_probe[2]
                or final.target_remaining_count != final_probe[3]
                or final.action_digest != expected_action):
            raise FormalAdapterError("G2 stage binding mismatch")
        parent_facts = tuple(MarkerFact(rule, key, mult) for rule, key, mult in prior)
        candidate_facts = tuple(MarkerFact(rule, key, mult) for rule, key, mult in current)
        hard: CheckStatus = "UNVERIFIED"
        if stored_final.hard_status == "PASSED":
            hard = "PASSED"
        elif stored_final.hard_status == "REJECTED":
            hard = "REJECTED"
        status: Literal["VERIFIED", "UNVERIFIED", "INVALID"] = "VERIFIED"
        reason = ""
        if stored_final.hard_status == "INVALID":
            status, reason = "INVALID", stored_final.reason or "invalid report"
        elif stored_final.hard_status == "REJECTED":
            status, reason = "VERIFIED", stored_final.reason
        elif (stored_final.hard_status == "UNVERIFIED"
              or stored_final.reason or final.status != "REPORTED"):
            status = "UNVERIFIED"
            reason = stored_final.reason or "final report unverified"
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
            hard_status=hard, hard_items=hard_items,
            catalog=_catalog(prior, current))
        index = 0 if request.side == "C" else 1
        clean_side = request.design.initial[index] == "clean"
        if (clean_side and not parent_facts and not candidate_facts
                and hard == "PASSED" and status == "VERIFIED"):
            return "ADVANCE"
        targets = self._materials.targets
        if not targets:
            targets = tuple(sorted({(rule, key) for rule, key, _ in prior}))
        policy = Policy("target_strict",
                        tuple(Location(rule, key) for rule, key in targets))
        verdict = judge(verification, policy)
        return str(verdict.decision)
