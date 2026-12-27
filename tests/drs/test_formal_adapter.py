"""Real-component formal adapter tests: fake gateway only, no real tools."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import pytest

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.connectivity import Endpoint, Extraction, RouteLayout
from rsi_eda.block.environment import Installation
from rsi_eda.block.normalize import ReportParser
from rsi_eda.block.sanity import ProcessResult
from rsi_eda.drs.formal_adapter import (
    AdapterGrant,
    AdapterMaterials,
    DrcReport,
    FormalAdapter,
    FormalAdapterError,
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
AUTH = "rt-offline-approval"
_RAW = (
    "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
    "<categories><category><name>'M1.S.1'</name><description>spacing</description>"
    "</category></categories></report-database>"
).encode()


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _hash0(text: str) -> str:
    return sha256(text.encode()).hexdigest()


class FakeParser:
    """Minimal ReportParser for an empty raw report."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        _ = path
        return {}

    def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                       design_type: str) -> dict[str, Any]:
        _ = parsed, case_name, design_type
        if self.fail:
            raise RuntimeError("parser failed")
        return {"rules": {}}

    def apply_dot_to_polygon_lookup(self, data: dict[str, Any],
                                    layout_script_path: str) -> int:
        _ = data, layout_script_path
        return 0

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        _ = data
        return 0

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        _ = violation
        return "key"


class FakeGateway:
    """Recording fake gateway; never touches KLayout, docker or the network."""

    def __init__(self, *, expected: Installation, reports: Mapping[tuple[str, str], DrcReport],
                 routes: tuple[RouteLayout, RouteLayout, Extraction] | None = None,
                 parser: ReportParser | None = None,
                 sanity_ok: bool = True,
                 raise_at: tuple[str, str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.expected = expected
        self.reports = reports
        self.routes = routes
        self.parser = parser or FakeParser()
        self.sanity_ok = sanity_ok
        self.raise_at = raise_at

    def _maybe_raise(self, method: str, detail: str) -> None:
        if self.raise_at == (method, detail):
            raise TimeoutError("fake gateway timeout")

    def measure_install(self, phase: str, request: FormalSideSpec) -> Installation:
        self.calls.append(("measure_install", f"{phase}:{request.side}"))
        self._maybe_raise("measure_install", phase)
        return self.expected

    def register_routes(self, request: FormalSideSpec
                        ) -> tuple[RouteLayout, RouteLayout, Extraction]:
        self.calls.append(("register_routes", request.side))
        self._maybe_raise("register_routes", request.side)
        if self.routes is not None:
            return self.routes
        return RouteLayout(()), RouteLayout(()), Extraction(require_lvs=False)

    def report_parser(self, request: FormalSideSpec) -> ReportParser:
        self.calls.append(("report_parser", request.side))
        self._maybe_raise("report_parser", request.side)
        return self.parser

    def sanity_run(self, command: tuple[str, ...]) -> ProcessResult:
        self.calls.append(("sanity_run", command[0]))
        self._maybe_raise("sanity_run", command[0])
        target = next(item.split("=", 1)[1] for item in command
                      if item.startswith("sanity_json_out="))
        if self.sanity_ok:
            Path(target).write_text(
                '{"passed": true, "connectivity_preserved": true, "seeds_checked": 7, '
                '"details": "ok"}')
            return ProcessResult(0, "sanity ok\n")
        Path(target).write_text(
            '{"passed": false, "connectivity_preserved": false, "seeds_checked": 7, '
            '"details": "broken"}')
        return ProcessResult(1, "sanity failed\n")

    def drc_report(self, request: FormalSideSpec, stage: str, action: str) -> DrcReport:
        _ = action
        self.calls.append(("drc_report", f"{request.side}:{stage}"))
        self._maybe_raise("drc_report", f"{request.side}:{stage}")
        return self.reports[request.side, stage]


@dataclass
class Materials:
    materials: AdapterMaterials
    expected: Installation
    gateway_kwargs: dict[str, Any]


def _materials(root: Path) -> Materials:
    root.mkdir(parents=True, exist_ok=True)
    bench = root / "bench"
    content = {
        "testcase/asap7/asap7.lydrc": b"deck-bytes",
        f"testcase/asap7/block/layout_script/{CASE}.py": b"original-script",
        f"testcase/asap7/block/gds/{CASE}.gds": b"original-gds",
        f"testcase/asap7/block/drc_report/{CASE}.drc.json": b"report-bytes",
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = bench / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    assets: AssetSet = inventory(bench, CASE)
    scripts = {}
    gds = {}
    reports = {}
    for side in ("C", "T"):
        script = root / "scripts" / f"{side}.py"
        script.parent.mkdir(exist_ok=True)
        script.write_text(f"script-{side}")
        gds_path = root / "gds" / f"{side}.gds"
        gds_path.parent.mkdir(exist_ok=True)
        gds_path.write_bytes(f"gds-{side}".encode())
        report = root / "reports" / f"{side}.xml"
        report.parent.mkdir(exist_ok=True)
        report.write_bytes(_RAW)
        scripts[side] = script
        gds[side] = gds_path
        reports[side] = report
    expected = Installation(
        image_tag="fake-image:rt", image_digest="0" * 64, klayout_version="0.30.14",
        python_version="3.12.14", dependencies=(("klayout", "0.30.14"),),
        benchmark_arg=str(assets.root), mounted_root=str(assets.root),
        fixed_deck_sha256=str(assets.entries["deck"].sha256), read_only=True,
        network_disabled=True)
    materials = AdapterMaterials(
        assets=assets, expected_install=expected, scripts=scripts, gds=gds,
        reports=reports, case=CASE, workdir=root / "work",
        targets=(("SPACE", "k1"),))
    return Materials(materials, expected, {})


def _adapter_manifest(prefix_digest: str = "a" * 64, index_sha: str = "b" * 64,
                      registration: str = "c" * 64,
                      tools: tuple[str, ...] = BOUNDARIES) -> FormalManifest:
    return freeze_manifest(AUTH, tools, prefix_digest, index_sha, registration)


def _spec(side: Literal["C", "T"], expected: str, design: Any) -> FormalSideSpec:
    return FormalSideSpec(
        side=side, pair_id="p1", base_digest="0" * 64, start_digest=side.lower() * 64,
        initial_state="violation", expected=expected, action="translate_x",
        rule_bundle="controlled", unit="dbu", measure=(6, 8), derived=("via_x", "gap"),
        block="block-1", inputs=("input-1",), seed=7, claim_id="claim-1",
        design=design)


def _reports() -> dict[tuple[str, str], DrcReport]:
    return {
        ("C", "initial"): DrcReport(_hash0("gds-ci"), _hash0("rep-ci"),
                                    markers=(("SPACE", "k1", 1),)),
        ("T", "initial"): DrcReport(_hash0("gds-ti"), _hash0("rep-ti"),
                                    markers=(("SPACE", "k1", 1),)),
        ("C", "final"): DrcReport(_hash0("gds-cf"), _hash0("rep-cf"),
                                  markers=(("SPACE", "k1", 1),)),
        ("T", "final"): DrcReport(_hash0("gds-tf"), _hash0("rep-tf"), markers=()),
    }


def test_adapter_boundaries_with_fake_gateway(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec_c = _spec("C", "violation", design)
    spec_t = _spec("T", "clean", design)
    gateway = FakeGateway(expected=built.expected, reports=_reports())
    adapter = FormalAdapter(gateway, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                            built.materials)
    seen: list[str] = []
    for spec in (spec_c, spec_t):
        identity = adapter.install_before(spec)
        assert adapter.install_after(spec) == identity
        seen.append(identity)
    assert seen[0] == seen[1]
    assert adapter.route(spec_c) and adapter.route(spec_t)
    assert adapter.normalize(spec_c) and adapter.normalize(spec_t)
    assert adapter.sanity(spec_c) == "clean" and adapter.sanity(spec_t) == "clean"
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    assert initial_c.status == "ADMITTED" and initial_t.status == "ADMITTED"
    assert initial_c.outcome == "violation" and initial_t.outcome == "violation"
    assert initial_c.gds_sha256 == _hash0("gds-ci")
    assert initial_c.report_digest == _hash0("rep-ci")
    assert initial_c.rule_bundle == "controlled" and initial_c.unit == "dbu"
    assert initial_c.measure == (6, 8)
    final_c = adapter.final_drc(spec_c, initial_c, "translate_x")
    final_t = adapter.final_drc(spec_t, initial_t, "translate_x")
    assert final_c.hard_status == "PASSED" and final_c.action_digest == _sha(
        b"translate_x")
    assert final_c.outcome == "violation" and final_t.outcome == "clean"
    assert final_c.markers == ("SPACE:k1:1",) and final_t.markers == ()
    assert not final_c.new_via and not final_t.new_via
    assert adapter.g2(spec_c, initial_c, final_c) == "REJECTED"
    assert adapter.g2(spec_t, initial_t, final_t) == "ADVANCE"
    assert [call[0] for call in gateway.calls] == [
        "measure_install", "measure_install", "measure_install", "measure_install",
        "register_routes", "register_routes", "report_parser", "report_parser",
        "sanity_run", "sanity_run",
        "drc_report", "drc_report", "drc_report", "drc_report"]


def test_adapter_gate_closed_on_manifest_authorization_and_roots(
        tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    reports = _reports()
    half = _adapter_manifest(tools=("install_before",))
    gateway = FakeGateway(expected=built.expected, reports=reports)
    adapter = FormalAdapter(gateway, AdapterGrant(half, AUTH, (root,)), built.materials)
    assert adapter.install_before(spec)
    calls = len(gateway.calls)
    with pytest.raises(PermissionError):
        adapter.route(spec)
    with pytest.raises(PermissionError):
        adapter.initial_drc(spec)
    assert len(gateway.calls) == calls == 1
    no_manifest = FakeGateway(expected=built.expected, reports=reports)
    blocked = FormalAdapter(no_manifest, AdapterGrant(None, AUTH, (root,)),
                            built.materials)
    with pytest.raises(PermissionError):
        blocked.install_before(spec)
    assert no_manifest.calls == []
    wrong_auth = FakeGateway(expected=built.expected, reports=reports)
    denied = FormalAdapter(wrong_auth, AdapterGrant(_adapter_manifest(), "other", (root,)),
                           built.materials)
    with pytest.raises(PermissionError):
        denied.route(spec)
    assert wrong_auth.calls == []
    tampered_manifest = FormalManifest(AUTH, BOUNDARIES, "a" * 64, "b" * 64, "c" * 64,
                                       "0" * 64)
    bad_manifest = FakeGateway(expected=built.expected, reports=reports)
    broken = FormalAdapter(bad_manifest, AdapterGrant(tampered_manifest, AUTH, (root,)),
                           built.materials)
    with pytest.raises(ValueError):
        broken.route(spec)
    assert bad_manifest.calls == []
    outside = root.parent / "outside-script.py"
    outside.write_text("outside")
    bad_materials = AdapterMaterials(
        assets=built.materials.assets, expected_install=built.expected,
        scripts={**built.materials.scripts, "C": outside},
        gds=built.materials.gds, reports=built.materials.reports, case=CASE,
        workdir=built.materials.workdir, targets=built.materials.targets)
    untouched = FakeGateway(expected=built.expected, reports=reports)
    with pytest.raises(PermissionError):
        FormalAdapter(untouched, AdapterGrant(_adapter_manifest(), AUTH, (root,)), bad_materials)
    assert untouched.calls == []


def test_adapter_fail_closed_on_route_sanity_normalize(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    endpoint = Endpoint(1, ((0, 0), (0, 10), (10, 10), (10, 0)))
    missing_routes = (RouteLayout(()), RouteLayout(()),
                      Extraction(endpoints=(endpoint,), require_lvs=False))
    gateway = FakeGateway(expected=built.expected, reports=_reports(),
                          routes=missing_routes)
    adapter = FormalAdapter(gateway, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                            built.materials)
    with pytest.raises(FormalAdapterError, match="route UNVERIFIED"):
        adapter.route(spec)
    bad_gateway = FakeGateway(expected=built.expected, reports=_reports(),
                              sanity_ok=False)
    bad_adapter = FormalAdapter(bad_gateway, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                                built.materials)
    with pytest.raises(FormalAdapterError, match="sanity REJECTED"):
        bad_adapter.sanity(spec)
    bad_parser = FakeGateway(expected=built.expected, reports=_reports(),
                             parser=FakeParser(fail=True))
    parse_adapter = FormalAdapter(bad_parser, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                                  built.materials)
    with pytest.raises(FormalAdapterError, match="normalize"):
        parse_adapter.normalize(spec)


def test_adapter_rejects_malformed_reports_drift_and_timeouts(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    reports = _reports()
    bad = dict(reports)
    bad[("C", "initial")] = DrcReport("bad", "bad")
    gateway = FakeGateway(expected=built.expected, reports=bad)
    adapter = FormalAdapter(gateway, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                            built.materials)
    with pytest.raises(FormalAdapterError):
        adapter.initial_drc(spec)
    drifted = dict(reports)
    drifted[("C", "final")] = DrcReport(
        _hash0("gds-cf"), _hash0("rep-ci"), markers=(("SPACE", "k1", 1),))
    gateway2 = FakeGateway(expected=built.expected, reports=drifted)
    adapter2 = FormalAdapter(gateway2, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                             built.materials)
    initial = adapter2.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="did not change"):
        adapter2.final_drc(spec, initial, "translate_x")
    with pytest.raises(FormalAdapterError, match="action mismatch"):
        adapter2.final_drc(spec, initial, "move_left")
    timeout_gateway = FakeGateway(expected=built.expected, reports=reports,
                                  raise_at=("drc_report", "C:initial"))
    timeout_adapter = FormalAdapter(timeout_gateway,
                                    AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                                    built.materials)
    with pytest.raises(TimeoutError):
        timeout_adapter.initial_drc(spec)
    weird = dict(reports)
    weird[("C", "final")] = DrcReport(_hash0("gds-cf"), _hash0("rep-cf"),
                                      hard_status="WEIRD")
    gateway3 = FakeGateway(expected=built.expected, reports=weird)
    adapter3 = FormalAdapter(gateway3, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                             built.materials)
    initial3 = adapter3.initial_drc(spec)
    with pytest.raises(FormalAdapterError):
        adapter3.final_drc(spec, initial3, "translate_x")


def test_formal_run_with_adapter_fake_gateway_offline_e2e(tmp_path: Path) -> None:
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
    built = _materials(root)
    gateway = FakeGateway(expected=built.expected, reports=_reports())
    adapter = FormalAdapter(gateway,
                            AdapterGrant(manifest, manifest.authorization, (root,)),
                            built.materials)
    ledger = FormalLedger(6)
    result = run_formal_drs(prefix, registration, design, booking, manifest, policy,
                            adapter, ledger, output, freeze=freeze)
    assert result.supported == result.valid == 1 and result.spent == 4
    assert result.remaining == 2 and result.receipt is None
    methods = [call[0] for call in gateway.calls]
    assert methods.count("drc_report") == 4
    assert methods.count("measure_install") == 4
    assert methods.count("sanity_run") == 2
    row = json.loads(result.index.read_bytes())
    assert row["verdict"]["status"] == "SUPPORTED"
    assert len(row["verdict"]["reports"]) == 4
    assert row["formal"] is True and row["controlled"] is False


def test_formal_run_adapter_error_is_invalid(tmp_path: Path) -> None:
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
    built = _materials(root)
    reports = _reports()
    reports[("T", "final")] = DrcReport("bad", "bad")
    gateway = FakeGateway(expected=built.expected, reports=reports)
    adapter = FormalAdapter(gateway,
                            AdapterGrant(manifest, manifest.authorization, (root,)),
                            built.materials)
    result = run_formal_drs(prefix, registration, design, booking, manifest, policy,
                            adapter, FormalLedger(6), output, freeze=freeze)
    assert result.invalid == 1 and result.valid == 0
    assert any("final_report" in reason for reason in result.reasons)
    assert result.spent == 4
