"""Real ToolGateway tests: fake executor only, no subprocess/docker/KLayout."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree as ET

import klayout.db as db
import pytest

from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.environment import Installation
from rsi_eda.block.materialize import RenderOutcome
from rsi_eda.block.normalize import ReportParser
from rsi_eda.block.sanity import ProcessResult
from rsi_eda.drs.formal_adapter import (
    AdapterGrant,
    AdapterMaterials,
    FormalAdapter,
    FormalAdapterError,
    MaterialFile,
)
from rsi_eda.drs.formal_gateway import (
    CandidateFiles,
    FormalToolGateway,
    GatewayConfig,
    GatewayError,
    GatewayLimits,
    RealToolExecutor,
    container_create_args,
    drc_command,
    probe_shell_script,
)
from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import (
    FormalManifest,
    FormalPolicy,
    freeze_manifest,
)
from rsi_eda.drs.formal_run import run_formal_drs
from rsi_eda.drs.formal_runtime import BOUNDARIES, FormalSideSpec
from rsi_eda.drs.formal_source import load_claim_registration, registration_digest
from rsi_eda.gates.g2 import Policy
from rsi_eda.repair.block_backend import RouteRequirement
from rsi_eda.runtime.budget import Charge, Ledger
from .test_formal_adapter import HARD_NAMES
from .test_formal_p99 import (
    _booking,
    _claim,
    _design,
    _evidence,
    _formal_prefix,
    _freeze,
    _manifest,
    _write_registration,
)
from .test_settlement import seeded

CASE = "Block2"
AUTH = "gw-offline-approval"
_SCRIPT = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block2 = layout.create_cell("Block2")
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 20), pya.Point(0, 20)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
layout.write("../gds/Block2.gds")
"""
_GOLDEN = json.dumps(
    {"rules": {"SPACE": {"violations": [{"key": "k1"}], "violation_count": 1}}},
    sort_keys=True).encode()


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _raw(values: Sequence[tuple[str, str]], tail: str = "") -> bytes:
    rules = sorted({rule for rule, _ in values}) or ["SPACE"]
    cats = "".join(
        f"<category><name>'{rule}'</name><description>{rule}</description></category>"
        for rule in rules)
    items = "".join(
        f"<item><category>'{rule}'</category><values><value>{key}</value></values></item>"
        for rule, key in values)
    text = (
        "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
        f"<categories>{cats}</categories><items>{items}</items></report-database>{tail}")
    return text.encode()


class ControlledParser:
    """Faithful minimal parser for the gateway raw report XML."""

    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        root = ET.parse(path).getroot()
        items: list[tuple[str, str]] = []
        container = root.find("items")
        if container is not None:
            for item in container.findall("item"):
                rule = (item.findtext("category") or "").strip("'")
                values = item.find("values")
                if values is None:
                    continue
                for value in values.findall("value"):
                    items.append((rule, value.text or ""))
        return {"items": items}

    def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                       design_type: str) -> dict[str, Any]:
        _ = case_name, design_type
        rules: dict[str, dict[str, Any]] = {}
        for rule, key in parsed["items"]:
            info = rules.setdefault(rule, {"violations": [], "violation_count": 0})
            info["violations"] = list(info["violations"]) + [{"key": key}]
            info["violation_count"] = int(info["violation_count"]) + 1
        return {"rules": rules}

    def apply_dot_to_polygon_lookup(self, data: dict[str, Any],
                                    layout_script_path: str) -> int:
        _ = data, layout_script_path
        return 0

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        _ = data
        return 0

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        return str(violation["key"])


@dataclass
class Fixture:
    root: Path
    materials: AdapterMaterials
    expected: Installation
    bench: Path


def _fixture(root: Path, *, raw: Mapping[str, bytes] | None = None,
             scripts: Mapping[str, bytes] | None = None,
             gds: Mapping[str, bytes] | None = None,
             golden: bytes | None = None,
             deck: bytes | None = None,
             layout_script: bytes | None = None,
             original_gds: bytes | None = None,
             case: str = CASE) -> Fixture:
    root.mkdir(parents=True, exist_ok=True)
    bench = root / "bench"
    content = {
        "testcase/asap7/asap7.lydrc": deck if deck is not None else b"deck-bytes",
        f"testcase/asap7/block/layout_script/{case}.py": (
            layout_script if layout_script is not None else _SCRIPT.encode()),
        f"testcase/asap7/block/gds/{case}.gds": (
            original_gds if original_gds is not None else b"original-gds-bytes"),
        f"testcase/asap7/block/drc_report/{case}.drc.json": (
            golden if golden is not None else _GOLDEN),
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = bench / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    assets: AssetSet = inventory(bench, case)
    script_files: dict[str, MaterialFile] = {}
    gds_files: dict[str, MaterialFile] = {}
    report_files: dict[str, MaterialFile] = {}
    for side in ("C", "T"):
        script_bytes = scripts.get(side) if scripts is not None else None
        if script_bytes is None:
            script_bytes = _SCRIPT.replace(
                "../gds/Block2.gds", f"{side}.gds").encode()
        script = root / "scripts" / f"{side}.py"
        script.parent.mkdir(exist_ok=True)
        script.write_bytes(script_bytes)
        gds_bytes = gds.get(side) if gds is not None else None
        if gds_bytes is None:
            gds_bytes = f"gds-initial-{side}".encode()
        gds_path = root / "gds" / f"{side}.gds"
        gds_path.parent.mkdir(exist_ok=True)
        gds_path.write_bytes(gds_bytes)
        report_bytes = raw.get(side) if raw is not None else None
        if report_bytes is None:
            report_bytes = _raw([("SPACE", "k1")])
        report = root / "reports" / f"{side}.xml"
        report.parent.mkdir(exist_ok=True)
        report.write_bytes(report_bytes)
        script_files[side] = MaterialFile(script, _sha(script_bytes))
        gds_files[side] = MaterialFile(gds_path, _sha(gds_bytes))
        report_files[side] = MaterialFile(report, _sha(report_bytes))
    expected = Installation(
        image_tag="fake-image:rt", image_digest="0" * 64,
        klayout_version="0.30.14", python_version="3.12.14",
        dependencies=(("klayout", "0.30.14"),),
        benchmark_arg=str(assets.root), mounted_root=str(assets.root),
        fixed_deck_sha256=str(assets.entries["deck"].sha256), read_only=True,
        network_disabled=True)
    materials = AdapterMaterials(
        assets=assets, expected_install=expected, scripts=script_files,
        gds=gds_files, reports=report_files, case=case,
        workdir=root / "work", targets=(("SPACE", "k1"),))
    return Fixture(root, materials, expected, bench)


def _gw_manifest(tools: tuple[str, ...] = BOUNDARIES) -> FormalManifest:
    return freeze_manifest(AUTH, tools, "a" * 64, "b" * 64, "c" * 64)


def _config(*, catalog: tuple[str, ...] = ("SPACE",),
            ledger: Ledger | None = None,
            route_requirement: RouteRequirement | None = None) -> GatewayConfig:
    return GatewayConfig(
        catalog=catalog, policy=Policy("block_progress"),
        ledger=ledger if ledger is not None
        else Ledger("gw-test", {"drc": 4, "sanity": 4}),
        charge=Charge(resource="drc", run_id="run-1", task_id="task-1",
                      revision=1, attempt_id=1, event_id="gw",
                      purpose="formal"),
        limits=GatewayLimits(drc_seconds=30.0, sanity_seconds=20.0,
                             render_seconds=10.0),
        route_requirement=route_requirement
        if route_requirement is not None else RouteRequirement())


def _gateway(built: Fixture, executor: FakeExecutor, *,
             manifest: FormalManifest | None = None,
             auth: str = AUTH, roots: tuple[Path, ...] | None = None,
             config: GatewayConfig | None = None) -> FormalToolGateway:
    grant = AdapterGrant(
        manifest if manifest is not None else _gw_manifest(), auth,
        roots if roots is not None else (built.root,))
    return FormalToolGateway(executor, grant, built.materials,
                             config if config is not None else _config())


def _adapter(built: Fixture, gateway: FormalToolGateway
             ) -> FormalAdapter:
    return FormalAdapter(
        gateway, AdapterGrant(_gw_manifest(), AUTH, (built.root,)),
        built.materials)


def _spec(side: Literal["C", "T"], design: Any) -> FormalSideSpec:
    return FormalSideSpec(
        side=side, pair_id="p1", base_digest="0" * 64, start_digest=side.lower() * 64,
        initial_state="violation", expected="violation" if side == "C" else "clean",
        action="translate_x", rule_bundle="controlled", unit="dbu",
        measure=(6, 8), derived=("via_x", "gap"), block="block-1",
        inputs=("input-1",), seed=7, claim_id="claim-1", design=design)


class FakeExecutor:
    """Recording fake executor; never starts a process or real tool."""

    def __init__(self, built: Fixture, *,
                 parser: ReportParser | None = None,
                 final_raw: Mapping[str, bytes] | None = None) -> None:
        self.built = built
        self.materials = built.materials
        self.calls: list[tuple[str, str]] = []
        self.parser = parser if parser is not None else ControlledParser()
        self.final_raw = dict(final_raw) if final_raw is not None else {
            "C": _raw([("SPACE", "k1")], "\n"),
            "T": _raw([], "\n"),
        }
        self.initial_reports = {
            side: self.materials.reports[side].path.read_bytes()
            for side in ("C", "T")}
        self.candidate_scripts: dict[str, bytes] = {
            side: self.materials.scripts[side].path.read_bytes()
            for side in ("C", "T")}
        self.candidate_gds: dict[str, bytes] = {
            side: f"gds-final-{side}".encode() for side in ("C", "T")}
        self.install_override: dict[tuple[str, str], Installation] = {}
        self.install_error: dict[tuple[str, str], BaseException] = {}
        self.read_error: dict[Path, BaseException] = {}
        self.parser_error: BaseException | None = None
        self.parser_override: object | None = None
        self.candidate_error: dict[str, BaseException] = {}
        self.candidate_mode: dict[str, str] = {}
        self.drc_modes: dict[tuple[str, str], str] = {}
        self.drc_report_override: dict[tuple[str, str], bytes] = {}
        self.sanity_modes: dict[tuple[str, str], str] = {}
        self.drc_by_digest: dict[str, bytes] = {}
        self.calibration_drc_rc = 0
        self.render_bytes: bytes | None = None
        self.render_code = 0
        self._stage_of_gds: dict[Path, tuple[str, str]] = {
            self.materials.gds[side].path: (side, "initial")
            for side in ("C", "T")}
        self.last_sanity_command: tuple[str, ...] | None = None

    def probe_install(self, phase: str, request: FormalSideSpec) -> Installation:
        detail = f"{phase}:{request.side}"
        self.calls.append(("probe_install", detail))
        error = self.install_error.get((phase, request.side))
        if error is not None:
            raise error
        return self.install_override.get((phase, request.side),
                                         self.built.expected)

    def read_bytes(self, path: Path) -> bytes:
        self.calls.append(("read_bytes", path.name))
        error = self.read_error.get(path)
        if error is not None:
            raise error
        return path.read_bytes()

    def load_parser(self, path: Path, sha256_digest: str) -> ReportParser:
        self.calls.append(("load_parser", sha256_digest[:8]))
        if self.parser_error is not None:
            raise self.parser_error
        if self.parser_override is not None:
            return self.parser_override  # type: ignore[return-value]
        return self.parser

    def prepare_candidate(self, request: FormalSideSpec, action: str,
                          assets: AssetSet, source_script: Path,
                          out_dir: Path, timeout: float) -> CandidateFiles:
        _ = assets, source_script, timeout
        side = request.side
        self.calls.append(("prepare_candidate", f"{side}:{action}"))
        error = self.candidate_error.get(side)
        if error is not None:
            raise error
        mode = self.candidate_mode.get(side, "ok")
        if mode == "bad_type":
            return object()  # type: ignore[return-value]
        if mode == "outside":
            return CandidateFiles(out_dir.parent / "outside.py",
                                  out_dir.parent / "outside.gds")
        if mode == "raise_init":
            raise RuntimeError("candidate init failed")
        out_dir.mkdir(parents=True, exist_ok=False)
        script_path = out_dir / "layout.py"
        gds_path = out_dir / "layout.gds"
        script_bytes = self.candidate_scripts[side]
        if mode == "bad_script":
            script_bytes = b"not a supported script\n"
        gds_bytes = self.candidate_gds[side]
        if mode == "same_gds":
            gds_bytes = self.materials.gds[side].path.read_bytes()
        script_path.write_bytes(script_bytes)
        if mode != "missing_gds":
            gds_path.write_bytes(gds_bytes)
        self._stage_of_gds[gds_path] = (side, "final")
        return CandidateFiles(script_path, gds_path)

    def render(self, script: Path, gds: Path) -> RenderOutcome:
        self.calls.append(("render", script.name))
        if self.render_bytes is not None:
            gds.write_bytes(self.render_bytes)
        return RenderOutcome(self.render_code, "render ok")

    def _stage(self, gds: Path) -> tuple[str, str]:
        found = self._stage_of_gds.get(gds)
        if found is None:
            raise ValueError(f"unexpected DRC GDS: {gds}")
        return found

    def start_drc(self, gds: Path, out_dir: Path, timeout: float | None
                  ) -> Callable[[], tuple[Path, int]]:
        _ = timeout
        try:
            side, stage = self._stage(gds)
        except ValueError:
            side, stage = "?", "calibration"
        self.calls.append(("start_drc", f"{side}:{stage}"))
        mode = self.drc_modes.get((side, stage), "ok")
        digest = _sha(gds.read_bytes())
        if mode == "launch_raise":
            raise RuntimeError("DRC launch refused")

        def wait() -> tuple[Path, int]:
            if mode == "timeout":
                raise TimeoutError("fake drc timeout")
            if mode == "bad_return":
                return ("not-a-path", 0)  # type: ignore[return-value]
            out_dir.mkdir(parents=True, exist_ok=False)
            report = out_dir / "report.lyrpt"
            if mode == "nonzero":
                report.write_bytes(self.drc_report_override.get(
                    (side, stage), self._report_bytes(side, stage, digest)))
                return report, 1
            if mode == "missing":
                return report, 0
            if mode == "malformed":
                report.write_bytes(b"<not-xml")
                return report, 0
            if mode == "bad_path":
                other = out_dir / "other.lyrpt"
                other.write_bytes(self._report_bytes(side, stage, digest))
                return other, 0
            data = self.drc_report_override.get((side, stage))
            if data is None:
                if digest in self.drc_by_digest:
                    data = self.drc_by_digest[digest]
                else:
                    data = self._report_bytes(side, stage, digest)
            if mode == "digest":
                data = _raw([("SPACE", "k2")])
            report.write_bytes(data)
            if mode == "mutate_gds":
                gds.write_bytes(gds.read_bytes() + b"tamper")
            if stage == "calibration":
                return report, self.calibration_drc_rc
            return report, 0

        return wait

    def _report_bytes(self, side: str, stage: str, digest: str) -> bytes:
        if stage == "prepare":
            return self.initial_reports.get(side, self.initial_reports["C"])
        if stage == "calibration":
            return self.drc_by_digest.get(digest, _raw([("SPACE", "k1")]))
        if stage == "initial":
            return self.initial_reports[side]
        return self.final_raw[side]

    def start_sanity(self, command: tuple[str, ...], timeout: float | None
                     ) -> Callable[[], ProcessResult]:
        _ = timeout
        self.last_sanity_command = command
        output = Path(next(item.split("=", 1)[1] for item in command
                           if item.startswith("sanity_json_out=")))
        modified = Path(next(item.split("=", 1)[1] for item in command
                             if item.startswith("modified_gds_path=")))
        found = self._stage_of_gds.get(modified)
        if found is None:
            side, stage = "?", "calibration"
        else:
            side, drc_stage = found
            stage = "prepare" if drc_stage == "initial" else "final"
        self.calls.append(("start_sanity", f"{side}:{stage}"))
        mode = self.sanity_modes.get((side, stage), "ok")

        def wait() -> ProcessResult:
            if mode == "timeout":
                raise TimeoutError("fake sanity timeout")
            if mode == "reject":
                output.write_text(json.dumps({
                    "passed": False, "connectivity_preserved": False,
                    "seeds_checked": 3, "details": "broken"}))
                return ProcessResult(1, "sanity rejected\n")
            if mode == "unverified":
                output.write_text("not json")
                return ProcessResult(0, "sanity odd\n")
            if mode == "abnormal":
                return ProcessResult(2, "sanity crashed\n")
            if mode == "missing_json":
                return ProcessResult(0, "sanity no json\n")
            output.write_text(json.dumps({
                "passed": True, "connectivity_preserved": True,
                "seeds_checked": 3, "details": "ok"}))
            return ProcessResult(0, "sanity ok\n")

        return wait


def _prepare(adapter: FormalAdapter, spec: FormalSideSpec) -> None:
    identity = adapter.install_before(spec)
    assert adapter.route(spec)
    assert adapter.normalize(spec)
    assert adapter.sanity(spec) == "clean"
    assert adapter.install_after(spec) == identity


def test_gateway_boundaries_and_drc_report_fields(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _fixture(root)
    executor = FakeExecutor(built)
    config = _config()
    gateway = _gateway(built, executor, config=config)
    adapter = _adapter(built, gateway)
    design = _design()
    spec_c = _spec("C", design)
    spec_t = _spec("T", design)
    for spec in (spec_c, spec_t):
        _prepare(adapter, spec)
    initial_c = gateway.drc_report(spec_c, "initial", "")
    final_c = gateway.drc_report(spec_c, "final", "translate_x")
    initial_t = gateway.drc_report(spec_t, "initial", "")
    final_t = gateway.drc_report(spec_t, "final", "translate_x")
    deck_sha = built.materials.assets.entries["deck"].sha256
    for side, report, final_report in (
            ("C", initial_c, final_c), ("T", initial_t, final_t)):
        assert report.gds_sha256 == built.materials.gds[side].sha256
        assert report.report_sha256 == built.materials.reports[side].sha256
        assert report.markers == (("SPACE", "k1", 1),)
        assert report.hard_status == "PASSED"
        assert report.rule_bundle == "controlled" and report.unit == "dbu"
        assert report.measure == (6, 8) and report.deck_sha256 == deck_sha
        assert report.confounded is False and report.reason == ""
        assert tuple(name for name, _, _ in report.hard_items) == HARD_NAMES
        assert all(state == "PASSED" for _, state, _ in report.hard_items)
        assert final_report.gds_sha256 != report.gds_sha256
        assert final_report.report_sha256 != report.report_sha256
        assert final_report.hard_status == "PASSED"
    assert final_t.markers == ()
    assert config.ledger.balance("drc").charged == 4
    assert config.ledger.balance("drc").completed == 4
    assert config.ledger.balance("sanity").charged == 4
    assert config.ledger.balance("sanity").completed == 4
    names = [name for name, _ in executor.calls]
    assert names.count("probe_install") == 4
    assert names.count("load_parser") == 2
    assert names.count("prepare_candidate") == 2
    assert names.count("start_drc") == 4
    assert names.count("start_sanity") == 4
    assert "render" not in names
    with pytest.raises(GatewayError, match="no retry"):
        gateway.drc_report(spec_c, "initial", "")
    assert [name for name, _ in executor.calls].count("start_drc") == 4


def test_gateway_formal_run_e2e_with_fake_executor(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "case"
    root.mkdir(parents=True)
    base_root = root / "base"
    base_root.mkdir()
    base, _, _, _ = seeded(base_root)
    prefix = _formal_prefix(root / "prefix-root", base)
    claim = _claim(prefix, _evidence(root))
    reg_path = _write_registration(root / "claims.json", (claim,))
    policy = FormalPolicy()
    registration = load_claim_registration(reg_path, prefix, policy)
    reg_digest = registration_digest(registration)
    design = _design()
    manifest = _manifest(prefix, reg_digest)
    freeze = _freeze(prefix, reg_digest, manifest)
    output = root / "run"
    booking = _booking(prefix, output, manifest)
    built = _fixture(root)
    executor = FakeExecutor(built)
    config = _config()
    gateway = FormalToolGateway(
        executor, AdapterGrant(manifest, manifest.authorization, (root,)),
        built.materials, config)
    adapter = FormalAdapter(
        gateway, AdapterGrant(manifest, manifest.authorization, (root,)),
        built.materials)
    result = run_formal_drs(
        prefix, registration, design, booking, manifest, policy, adapter,
        FormalLedger(6), output, freeze=freeze)
    assert result.supported == result.valid == 1 and result.spent == 4
    assert result.remaining == 2 and result.receipt is None
    row = json.loads(result.index.read_bytes())
    assert row["verdict"]["status"] == "SUPPORTED"
    assert len(row["verdict"]["reports"]) == 4
    assert row["formal"] is True and row["controlled"] is False
    names = [name for name, _ in executor.calls]
    assert names.count("start_drc") == 4
    assert names.count("start_sanity") == 4
    assert names.count("prepare_candidate") == 2
    assert names.count("probe_install") == 4
    assert config.ledger.balance("drc").charged == 4
    assert config.ledger.balance("sanity").charged == 4


def test_gateway_gates_close_with_zero_executor_calls(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _fixture(root)
    design = _design()
    spec = _spec("C", design)
    executor = FakeExecutor(built)
    missing = FormalToolGateway(
        executor, AdapterGrant(None, AUTH, (root,)), built.materials, _config())
    with pytest.raises(PermissionError):
        missing.measure_install("before", spec)
    assert executor.calls == []
    wrong_auth = _gateway(built, executor, auth="other")
    with pytest.raises(PermissionError):
        wrong_auth.measure_install("before", spec)
    assert executor.calls == []
    tampered = FormalManifest(AUTH, BOUNDARIES, "a" * 64, "b" * 64, "c" * 64,
                              "0" * 64)
    bad = _gateway(built, executor, manifest=tampered)
    with pytest.raises(ValueError):
        bad.measure_install("before", spec)
    assert executor.calls == []
    partial = _gateway(built, executor, manifest=_gw_manifest(("install_before",)))
    for call in (
        partial.register_routes,
        partial.report_parser,
        lambda item: partial.drc_report(item, "initial", ""),
        lambda item: partial.drc_report(item, "final", "translate_x"),
        lambda item: partial.sanity_run(("x",)),
    ):
        with pytest.raises(PermissionError):
            call(spec)
    with pytest.raises(PermissionError):
        partial.measure_install("after", spec)
    assert executor.calls == []
    outside = root.parent / "outside-script.py"
    outside.write_text("outside")
    bad_materials = replace(
        built.materials,
        scripts={**built.materials.scripts,
                 "C": MaterialFile(outside, _sha(b"outside"))})
    with pytest.raises(PermissionError):
        FormalToolGateway(executor, AdapterGrant(_gw_manifest(), AUTH, (root,)),
                          bad_materials, _config())
    assert executor.calls == []
    other_root = root / "other"
    other_root.mkdir()
    with pytest.raises(PermissionError):
        _gateway(built, executor, roots=(other_root,))
    assert executor.calls == []
    gateway = _gateway(built, executor)
    bad_spec = replace(spec, pair_id="a/../../../escape")
    with pytest.raises(GatewayError, match="unsafe pair id"):
        gateway.measure_install("before", bad_spec)
    with pytest.raises(GatewayError, match="invalid side"):
        gateway.measure_install(
            "before", replace(spec, side="X"))  # type: ignore[arg-type]
    assert executor.calls == []
    built.materials.scripts["C"].path.write_text("tampered-script")
    with pytest.raises((FormalAdapterError, ValueError)):
        gateway.measure_install("before", spec)
    assert executor.calls == []


def test_real_executor_command_builders_without_subprocess(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("subprocess must not run in tests")

    monkeypatch.setattr("subprocess.Popen", boom)
    monkeypatch.setattr("subprocess.run", boom)
    digest = "sha256:" + "a" * 64
    args = container_create_args(
        docker="docker", name="rsi-gw-test", image_digest=digest,
        command=("klayout", "-b", "-r", "/deck.lydrc"),
        mounts=((Path("/tmp"), "/benchmark", False),
                (Path("/var/tmp"), "/out", True)),
        uid=1000, gid=1000)
    assert args[0] == "docker" and args[1] == "create"
    for flag, value in (("--pull", "never"), ("--network", "none"),
                        ("--read-only", None), ("--cap-drop", "ALL"),
                        ("--security-opt", "no-new-privileges")):
        assert flag in args
        if value is not None:
            assert args[args.index(flag) + 1] == value
    assert digest in args
    assert "--mount" in args
    assert any("dst=/benchmark,readonly" in item for item in args)
    assert any("dst=/out" in item and "readonly" not in item for item in args)
    with pytest.raises(ValueError):
        container_create_args(
            docker="docker", name="rsi-gw-test", image_digest="latest",
            command=("klayout",), mounts=(), uid=1, gid=1)
    script = probe_shell_script("testcase/asap7/asap7.lydrc")
    assert "klayout -v" in script
    assert "sha256sum /benchmark/testcase/asap7/asap7.lydrc" in script
    with pytest.raises(ValueError):
        probe_shell_script("/absolute/deck")
    command = drc_command("/benchmark/testcase/asap7/asap7.lydrc",
                          "/input/input.gds", "/out/report.lyrpt")
    assert command == (
        "klayout", "-b", "-r", "/benchmark/testcase/asap7/asap7.lydrc",
        "-rd", "in_gds=/input/input.gds", "-rd", "report_file=/out/report.lyrpt")
    with pytest.raises(ValueError):
        drc_command("relative", "/input/input.gds", "/out/report.lyrpt")
    executor = RealToolExecutor(
        bench=tmp_path / "bench", root=tmp_path / "root", case=CASE,
        image_tag="drc-benchmark:latest", image_digest=digest,
        allowed_roots=(tmp_path.resolve(),))
    assert executor.image_digest == digest and executor.docker == "docker"
    with pytest.raises(PermissionError):
        executor.prepare_candidate(
            _spec("C", _design()), "translate_x",
            _fixture(tmp_path / "fixture").materials.assets,
            tmp_path / "script.py", tmp_path / "out", 1.0)
    with pytest.raises(ValueError):
        RealToolExecutor(
            bench=tmp_path / "bench", root=tmp_path / "bench" / "root",
            case=CASE, image_tag="tag", image_digest=digest,
            allowed_roots=(tmp_path.resolve(),))
    with pytest.raises(ValueError):
        RealToolExecutor(
            bench=tmp_path / "bench", root=tmp_path / "root", case=CASE,
            image_tag="tag", image_digest="latest",
            allowed_roots=(tmp_path.resolve(),))
    with pytest.raises(ValueError):
        RealToolExecutor(
            bench=Path("relative-bench"), root=tmp_path / "root", case=CASE,
            image_tag="tag", image_digest=digest,
            allowed_roots=(tmp_path.resolve(),))


def test_gateway_install_route_and_parser_failures_no_retry(
        tmp_path: Path) -> None:
    spec = _spec("C", _design())
    root = tmp_path.resolve() / "install"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    executor.install_override[("before", "C")] = replace(
        built.expected, klayout_version="9.9.9")
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="install before"):
        gateway.measure_install("before", spec)
    assert executor.calls == [("probe_install", "before:C")]
    with pytest.raises(GatewayError, match="no retry"):
        gateway.measure_install("before", spec)
    assert len(executor.calls) == 1
    root = tmp_path.resolve() / "probe-timeout"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    executor.install_error[("before", "C")] = TimeoutError("probe timeout")
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="probe failed"):
        gateway.measure_install("before", spec)
    assert len(executor.calls) == 1
    root = tmp_path.resolve() / "after-without-before"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="missing before installation"):
        gateway.measure_install("after", spec)
    assert executor.calls == []
    root = tmp_path.resolve() / "route-unsupported"
    root.mkdir()
    built = _fixture(root, scripts={"C": b"not a supported script\n"})
    executor = FakeExecutor(built)
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="unsupported layout script"):
        gateway.register_routes(spec)
    calls = len(executor.calls)
    assert calls == 2
    with pytest.raises(GatewayError, match="no retry"):
        gateway.register_routes(spec)
    assert len(executor.calls) == calls
    root = tmp_path.resolve() / "route-lvs"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    gateway = _gateway(
        built, executor,
        config=_config(route_requirement=RouteRequirement(require_lvs=True)))
    with pytest.raises(GatewayError, match="route UNVERIFIED: missing lvs evidence"):
        gateway.register_routes(spec)
    root = tmp_path.resolve() / "parser-invalid"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    executor.parser_override = object()
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="invalid report parser"):
        gateway.report_parser(spec)
    assert [name for name, _ in executor.calls] == ["load_parser"]
    with pytest.raises(GatewayError, match="no retry"):
        gateway.report_parser(spec)
    assert [name for name, _ in executor.calls] == ["load_parser"]
    root = tmp_path.resolve() / "read-failure"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    executor.read_error[built.materials.scripts["C"].path] = OSError("disk")
    gateway = _gateway(built, executor)
    with pytest.raises(GatewayError, match="read script C failed"):
        gateway.register_routes(spec)
    assert len(executor.calls) == 2


def test_gateway_sanity_failures_and_accounting_no_retry(
        tmp_path: Path) -> None:
    design = _design()
    for index, (mode, pattern) in enumerate((
            ("timeout", "sanity failed: TimeoutError"),
            ("reject", "sanity REJECTED"),
            ("unverified", "sanity UNVERIFIED: unreadable sanity json"),
            ("abnormal", "sanity UNVERIFIED: abnormal exit 2"),
            ("missing_json", "sanity UNVERIFIED: missing sanity json"))):
        root = tmp_path.resolve() / f"sanity-{index}"
        root.mkdir()
        built = _fixture(root)
        executor = FakeExecutor(built)
        executor.sanity_modes[("C", "prepare")] = mode
        config = _config()
        gateway = _gateway(built, executor, config=config)
        adapter = _adapter(built, gateway)
        spec = _spec("C", design)
        adapter.normalize(spec)
        if mode == "timeout":
            with pytest.raises(GatewayError, match=pattern):
                adapter.sanity(spec)
            assert executor.last_sanity_command is not None
            calls = len(executor.calls)
            with pytest.raises(GatewayError, match="no retry"):
                gateway.sanity_run(executor.last_sanity_command)
            assert len(executor.calls) == calls
        else:
            with pytest.raises(FormalAdapterError, match=pattern):
                adapter.sanity(spec)
        assert [name for name, _ in executor.calls].count("start_sanity") == 1
        assert config.ledger.balance("sanity").charged == 1
        assert config.ledger.balance("sanity").failed == 1
    root = tmp_path.resolve() / "sanity-budget"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    ledger = Ledger("gw-test", {"drc": 4, "sanity": 0})
    gateway = _gateway(built, executor, config=_config(ledger=ledger))
    adapter = _adapter(built, gateway)
    spec = _spec("C", design)
    adapter.normalize(spec)
    with pytest.raises(GatewayError, match="sanity not booked"):
        adapter.sanity(spec)
    assert [name for name, _ in executor.calls].count("start_sanity") == 0
    assert ledger.balance("sanity").charged == 0


def test_gateway_drc_failures_no_retry(tmp_path: Path) -> None:
    cases = (
        ("nonzero", "drc initial failed: RuntimeError: drc exit 1"),
        ("missing", "report present=False"),
        ("timeout", "TimeoutError: fake drc timeout"),
        ("launch_raise", "RuntimeError: DRC launch refused"),
        ("digest", "initial report digest differs from frozen report"),
        ("mutate_gds", "DRC input GDS changed"),
        ("bad_path", "unexpected DRC report path"),
        ("bad_return", "drc initial failed: AttributeError"),
    )
    for index, (mode, pattern) in enumerate(cases):
        root = tmp_path.resolve() / f"drc-{index}"
        root.mkdir()
        built = _fixture(root)
        executor = FakeExecutor(built)
        config = _config()
        gateway = _gateway(built, executor, config=config)
        adapter = _adapter(built, gateway)
        spec = _spec("C", _design())
        _prepare(adapter, spec)
        executor.drc_modes[("C", "initial")] = mode
        with pytest.raises(GatewayError, match=pattern):
            gateway.drc_report(spec, "initial", "")
        drc_calls = [name for name, _ in executor.calls].count("start_drc")
        assert drc_calls == 1
        if mode == "mutate_gds":
            with pytest.raises((GatewayError, FormalAdapterError)):
                gateway.drc_report(spec, "initial", "")
        else:
            with pytest.raises(GatewayError, match="no retry"):
                gateway.drc_report(spec, "initial", "")
        assert [name for name, _ in executor.calls].count("start_drc") == 1
        balance = config.ledger.balance("drc")
        assert balance.charged == 1
        if mode in ("timeout", "nonzero", "missing", "bad_return"):
            assert balance.failed == 1
        if mode == "launch_raise":
            assert balance.not_started == 1
    root = tmp_path.resolve() / "drc-budget"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    ledger = Ledger("gw-test", {"drc": 0, "sanity": 4})
    gateway = _gateway(built, executor, config=_config(ledger=ledger))
    adapter = _adapter(built, gateway)
    spec = _spec("C", _design())
    _prepare(adapter, spec)
    with pytest.raises(GatewayError, match="drc not booked"):
        gateway.drc_report(spec, "initial", "")
    assert [name for name, _ in executor.calls].count("start_drc") == 0
    with pytest.raises(GatewayError, match="no retry"):
        gateway.drc_report(spec, "initial", "")
    assert [name for name, _ in executor.calls].count("start_drc") == 0


def test_gateway_final_candidate_and_sanity_failures(tmp_path: Path) -> None:
    candidate_cases = (
        ("candidate_error", "candidate prep failed"),
        ("timeout_error", "candidate prep failed"),
        ("missing_gds", "candidate gds missing"),
        ("outside", "candidate script escapes candidate output"),
        ("bad_script", "unsupported candidate script"),
        ("same_gds", "final GDS digest did not change"),
        ("bad_type", "invalid candidate files"),
        ("raise_init", "candidate prep failed"),
    )
    for index, (mode, pattern) in enumerate(candidate_cases):
        root = tmp_path.resolve() / f"candidate-{index}"
        root.mkdir()
        built = _fixture(root)
        executor = FakeExecutor(built)
        config = _config()
        gateway = _gateway(built, executor, config=config)
        adapter = _adapter(built, gateway)
        spec = _spec("C", _design())
        _prepare(adapter, spec)
        if mode == "candidate_error":
            executor.candidate_error["C"] = RuntimeError("no candidate")
        elif mode == "timeout_error":
            executor.candidate_error["C"] = TimeoutError("candidate timeout")
        elif mode == "raise_init":
            executor.candidate_mode["C"] = "raise_init"
        else:
            executor.candidate_mode["C"] = mode
        assert gateway.drc_report(spec, "initial", "").hard_status == "PASSED"
        before = [name for name, _ in executor.calls].count("start_drc")
        with pytest.raises(GatewayError, match=pattern):
            gateway.drc_report(spec, "final", "translate_x")
        assert [name for name, _ in executor.calls].count("start_drc") == before
        with pytest.raises(GatewayError, match="no retry"):
            gateway.drc_report(spec, "final", "translate_x")
        assert [name for name, _ in executor.calls].count("start_drc") == before
    root = tmp_path.resolve() / "final-same-report"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    gateway = _gateway(built, executor)
    adapter = _adapter(built, gateway)
    spec = _spec("C", _design())
    _prepare(adapter, spec)
    assert gateway.drc_report(spec, "initial", "").hard_status == "PASSED"
    executor.drc_report_override[("C", "final")] = (
        built.materials.reports["C"].path.read_bytes())
    with pytest.raises(GatewayError, match="final report digest did not change"):
        gateway.drc_report(spec, "final", "translate_x")
    root = tmp_path.resolve() / "final-malformed"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    gateway = _gateway(built, executor)
    adapter = _adapter(built, gateway)
    spec = _spec("C", _design())
    _prepare(adapter, spec)
    assert gateway.drc_report(spec, "initial", "").hard_status == "PASSED"
    executor.drc_modes[("C", "final")] = "malformed"
    with pytest.raises(GatewayError, match="normalize UNVERIFIED: unreadable raw report"):
        gateway.drc_report(spec, "final", "translate_x")
    assert [name for name, _ in executor.calls].count("start_drc") == 2
    root = tmp_path.resolve() / "final-sanity-timeout"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    gateway = _gateway(built, executor)
    adapter = _adapter(built, gateway)
    spec = _spec("C", _design())
    _prepare(adapter, spec)
    assert gateway.drc_report(spec, "initial", "").hard_status == "PASSED"
    executor.sanity_modes[("C", "final")] = "timeout"
    with pytest.raises(GatewayError, match="final sanity"):
        gateway.drc_report(spec, "final", "translate_x")
    assert [name for name, _ in executor.calls].count("start_drc") == 1
    for index, (mode, expected) in enumerate((
            ("reject", "REJECTED"), ("unverified", "UNVERIFIED"))):
        root = tmp_path.resolve() / f"final-sanity-{index}"
        root.mkdir()
        built = _fixture(root)
        executor = FakeExecutor(built)
        gateway = _gateway(built, executor)
        adapter = _adapter(built, gateway)
        spec = _spec("C", _design())
        _prepare(adapter, spec)
        assert gateway.drc_report(spec, "initial", "").hard_status == "PASSED"
        executor.sanity_modes[("C", "final")] = mode
        report = gateway.drc_report(spec, "final", "translate_x")
        assert report.hard_status == expected
        assert report.reason and "protection" in report.reason
        states = {name: state for name, state, _ in report.hard_items}
        assert states["protection"] == expected
        assert [name for name, _ in executor.calls].count("start_drc") == 2


def _gds_pair(root: Path) -> tuple[bytes, bytes]:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "clean.gds"
    layout = db.Layout()
    layout.dbu = 0.00025
    cell = layout.create_cell("Block2")
    cell.shapes(layout.layer(20, 0)).insert(db.Box(0, 0, 100, 20))
    layout.write(str(path))
    clean = path.read_bytes()
    raw = bytearray(clean)
    marker = raw.find(b"\x00\x1c\x01\x02")
    assert marker >= 0
    raw[marker + 4] ^= 0x01
    return bytes(raw), clean


def _calibration_fixture(root: Path) -> Fixture:
    mutated, _clean = _gds_pair(root)
    golden = json.dumps(
        {"rules": {"S.1": {"violations": [{"key": "v1"}],
                           "violation_count": 1}}},
        sort_keys=True).encode()
    raw = _raw([("S.1", "v1")])
    return _fixture(root, raw={"C": raw, "T": raw}, golden=golden,
                    layout_script=_SCRIPT.encode(), original_gds=mutated)


def test_gateway_d11_calibration_wiring(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "cal"
    built = _calibration_fixture(root)
    _mutated, clean = _gds_pair(root / "pair")
    parser = ControlledParser()
    executor = FakeExecutor(built, parser=parser)
    executor.render_bytes = clean
    raw = _raw([("S.1", "v1")])
    original_digest = built.materials.assets.entries["gds"].sha256
    assert original_digest is not None
    executor.drc_by_digest = {original_digest: raw, _sha(clean): raw}
    config = _config(catalog=("S.1",))
    gateway = _gateway(built, executor, config=config)
    workdir = root / "calibration"
    result = gateway.calibrate(workdir, ("S.1",))
    assert result.status == "QUALIFIED", result.reason
    assert result.positions == (("S.1", "v1", 1),)
    assert result.record_path == str(workdir / "calibration.json")
    assert (workdir / "calibration.json").is_file()
    names = [name for name, _ in executor.calls]
    assert names.count("render") == 1
    assert names.count("start_drc") == 2
    assert names.count("start_sanity") == 1
    assert names.count("load_parser") == 1
    assert config.ledger.balance("drc").charged == 0
    root2 = tmp_path.resolve() / "cal-fail"
    built2 = _calibration_fixture(root2)
    _mutated2, clean2 = _gds_pair(root2 / "pair")
    executor2 = FakeExecutor(built2, parser=ControlledParser())
    executor2.render_bytes = clean2
    digest2 = built2.materials.assets.entries["gds"].sha256
    assert digest2 is not None
    executor2.drc_by_digest = {digest2: raw, _sha(clean2): raw}
    executor2.calibration_drc_rc = 1
    gateway2 = _gateway(built2, executor2, config=_config(catalog=("S.1",)))
    failed = gateway2.calibrate(root2 / "calibration", ("S.1",))
    assert failed.status == "UNVERIFIED"
    assert "drc unverified" in failed.reason
    assert [name for name, _ in executor2.calls].count("start_drc") == 2
    root3 = tmp_path.resolve() / "cal-gate"
    built3 = _calibration_fixture(root3)
    executor3 = FakeExecutor(built3)
    gateway3 = _gateway(
        built3, executor3, manifest=_gw_manifest(("route",)),
        config=_config(catalog=("S.1",)))
    with pytest.raises(PermissionError):
        gateway3.calibrate(root3 / "calibration", ("S.1",))
    assert executor3.calls == []


def test_gateway_d10_failure_and_missing_material_fail_closed(
        tmp_path: Path) -> None:
    root = tmp_path.resolve() / "d10-fail"
    root.mkdir()
    built = _fixture(root)
    executor = FakeExecutor(built)
    config = _config(catalog=("OTHER",))
    gateway = _gateway(built, executor, config=config)
    adapter = _adapter(built, gateway)
    spec = _spec("C", _design())
    _prepare(adapter, spec)
    with pytest.raises(GatewayError,
                       match="D10 verification INVALID: catalog does not cover rules"):
        gateway.drc_report(spec, "initial", "")
    assert [name for name, _ in executor.calls].count("start_drc") == 1
    root2 = tmp_path.resolve() / "missing-material"
    root2.mkdir()
    built2 = _fixture(root2)
    executor2 = FakeExecutor(built2)
    built2.materials.scripts["C"].path.unlink()
    with pytest.raises((FormalAdapterError, ValueError)):
        _gateway(built2, executor2)
    assert executor2.calls == []
