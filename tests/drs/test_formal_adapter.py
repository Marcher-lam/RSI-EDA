"""Real-component formal adapter tests: fake gateway only, no real tools."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import pytest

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
    MaterialFile,
)
from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import (
    FormalManifest,
    FormalPolicy,
    PairBooking,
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
    "<categories><category><name>'SPACE'</name><description>spacing</description>"
    "</category></categories><items><item><category>'SPACE'</category>"
    "<values><value>1</value></values></item></items></report-database>"
).encode()
_RAW_CLEAN = (
    "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
    "<categories><category><name>'SPACE'</name><description>spacing</description>"
    "</category></categories></report-database>"
).encode()
_RAW_VIA = (
    "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
    "<categories><category><name>'VIA'</name><description>via</description>"
    "</category></categories><items><item><category>'VIA'</category>"
    "<values><value>1</value></values></item></items></report-database>"
).encode()
HARD_NAMES = ("objects", "authorization", "protection", "reachability",
              "partitions", "no_shorts")


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _hash0(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def _hard_items(state: str = "PASSED",
                bad: tuple[str, ...] = ()) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    rows: list[tuple[str, str, tuple[str, ...]]] = []
    for name in HARD_NAMES:
        if name in bad:
            rows.append((name, state, ("fake detail",)))
        else:
            rows.append((name, "PASSED", ()))
    return tuple(rows)


class FakeParser:
    """Minimal ReportParser; default yields one SPACE:k1 violation."""

    def __init__(self, *, fail: bool = False,
                 rules: dict[str, dict[str, Any]] | None = None) -> None:
        self.fail = fail
        self.rules = rules

    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        _ = path
        return {}

    def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                       design_type: str) -> dict[str, Any]:
        _ = parsed, case_name, design_type
        if self.fail:
            raise RuntimeError("parser failed")
        if self.rules is not None:
            total = 0
            for info in self.rules.values():
                violations = info.get("violations", [])
                total += int(info.get("violation_count", len(violations)))
            return {"rules": self.rules, "total_violations": total}
        return {
            "rules": {"SPACE": {"violations": [{"type": "spacing", "bbox": [0, 0, 1, 1]}],
                                "violation_count": 1}},
            "total_violations": 1,
        }

    def apply_dot_to_polygon_lookup(self, data: dict[str, Any],
                                    layout_script_path: str) -> int:
        _ = data, layout_script_path
        return 0

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        _ = data
        return 0

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        _ = violation
        return "k1"


class FakeGateway:
    """Recording fake gateway; never touches KLayout, docker or the network."""

    def __init__(self, *, expected: Installation, reports: Mapping[tuple[str, str], DrcReport],
                 routes: tuple[RouteLayout, RouteLayout, Extraction] | None = None,
                 parser: ReportParser | None = None,
                 parsers: Mapping[str, ReportParser] | None = None,
                 sanity_ok: bool = True,
                 raise_at: tuple[str, str] | None = None,
                 install_before: Installation | None = None,
                 install_after: Installation | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.expected = expected
        self.reports = reports
        self.routes = routes
        self.parser = parser or FakeParser()
        self.parsers = parsers
        self.sanity_ok = sanity_ok
        self.raise_at = raise_at
        self.install_before = install_before
        self.install_after = install_after

    def _maybe_raise(self, method: str, detail: str) -> None:
        if self.raise_at == (method, detail):
            raise TimeoutError("fake gateway timeout")

    def measure_install(self, phase: str, request: FormalSideSpec) -> Installation:
        self.calls.append(("measure_install", f"{phase}:{request.side}"))
        self._maybe_raise("measure_install", phase)
        if phase == "after" and self.install_after is not None:
            return self.install_after
        if phase == "before" and self.install_before is not None:
            return self.install_before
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
        if self.parsers is not None and request.side in self.parsers:
            return self.parsers[request.side]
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


def _materials(root: Path, *, raw: Mapping[str, bytes] | None = None,
               targets: tuple[tuple[str, str], ...] = (("SPACE", "k1"),)) -> Materials:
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
    scripts: dict[str, MaterialFile] = {}
    gds: dict[str, MaterialFile] = {}
    reports: dict[str, MaterialFile] = {}
    for side in ("C", "T"):
        script_bytes = f"script-{side}".encode()
        script = root / "scripts" / f"{side}.py"
        script.parent.mkdir(exist_ok=True)
        script.write_bytes(script_bytes)
        gds_bytes = f"gds-{side}".encode()
        gds_path = root / "gds" / f"{side}.gds"
        gds_path.parent.mkdir(exist_ok=True)
        gds_path.write_bytes(gds_bytes)
        report_bytes = raw[side] if raw is not None and side in raw else _RAW
        report = root / "reports" / f"{side}.xml"
        report.parent.mkdir(exist_ok=True)
        report.write_bytes(report_bytes)
        scripts[side] = MaterialFile(script, _sha(script_bytes))
        gds[side] = MaterialFile(gds_path, _sha(gds_bytes))
        reports[side] = MaterialFile(report, _sha(report_bytes))
    expected = Installation(
        image_tag="fake-image:rt", image_digest="0" * 64, klayout_version="0.30.14",
        python_version="3.12.14", dependencies=(("klayout", "0.30.14"),),
        benchmark_arg=str(assets.root), mounted_root=str(assets.root),
        fixed_deck_sha256=str(assets.entries["deck"].sha256), read_only=True,
        network_disabled=True)
    materials = AdapterMaterials(
        assets=assets, expected_install=expected, scripts=scripts, gds=gds,
        reports=reports, case=CASE, workdir=root / "work", targets=targets)
    return Materials(materials, expected, {})


def _drc(built: Materials, side: str, stage: str,
         markers: tuple[tuple[str, str, int], ...], *, design: Any = None,
         hard_status: str = "PASSED", reason: str = "",
         hard_items: tuple[tuple[str, str, tuple[str, ...]], ...] | None = None,
         gds_sha256: str | None = None,
         report_sha256: str | None = None) -> DrcReport:
    design = design if design is not None else _design()
    materials = built.materials
    if gds_sha256 is None:
        gds_sha256 = (materials.gds[side].sha256 if stage == "initial"
                      else _hash0(f"gds-{side}-final"))
    if report_sha256 is None:
        report_sha256 = (materials.reports[side].sha256 if stage == "initial"
                         else _hash0(f"report-{side}-final"))
    if hard_items is None:
        hard_items = () if hard_status == "INVALID" else _hard_items()
    return DrcReport(
        gds_sha256, report_sha256, hard_status=hard_status, markers=markers,
        hard_items=hard_items, rule_bundle=design.rule_bundle, unit=design.unit,
        measure=design.measure,
        deck_sha256=str(materials.assets.entries["deck"].sha256), reason=reason)


def _reports(built: Materials, *, design: Any = None
             ) -> dict[tuple[str, str], DrcReport]:
    return {
        ("C", "initial"): _drc(built, "C", "initial", (("SPACE", "k1", 1),),
                               design=design),
        ("T", "initial"): _drc(built, "T", "initial", (("SPACE", "k1", 1),),
                               design=design),
        ("C", "final"): _drc(built, "C", "final", (("SPACE", "k1", 1),),
                             design=design),
        ("T", "final"): _drc(built, "T", "final", (), design=design),
    }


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


def _adapter(built: Materials, gateway: FakeGateway,
             root: Path) -> FormalAdapter:
    return FormalAdapter(gateway, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                         built.materials)


def test_adapter_boundaries_with_fake_gateway(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec_c = _spec("C", "violation", design)
    spec_t = _spec("T", "clean", design)
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    adapter = _adapter(built, gateway, root)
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
    assert initial_c.gds_sha256 == built.materials.gds["C"].sha256
    assert initial_c.report_digest == built.materials.reports["C"].sha256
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
    reports = _reports(built)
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
    bad_materials = replace(
        built.materials,
        scripts={**built.materials.scripts,
                 "C": MaterialFile(outside, _sha(b"outside"))})
    untouched = FakeGateway(expected=built.expected, reports=reports)
    with pytest.raises(PermissionError):
        FormalAdapter(untouched, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                      bad_materials)
    assert untouched.calls == []
    outside_work = replace(built.materials, workdir=root.parent / "outside-work")
    with pytest.raises(PermissionError):
        FormalAdapter(untouched, AdapterGrant(_adapter_manifest(), AUTH, (root,)),
                      outside_work)
    assert untouched.calls == []


def test_adapter_rejects_unsafe_pair_ids_and_output_escape(tmp_path: Path) -> None:
    root = (tmp_path.resolve() / "case")
    root.mkdir(parents=True)
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    adapter = _adapter(built, gateway, root)
    bad_ids = ("a/../../../escape", "..", ".", "", "a/b", "a b", "../x", "/abs")
    for bad in bad_ids:
        bad_spec = replace(spec, pair_id=bad)
        with pytest.raises(FormalAdapterError, match="unsafe pair id"):
            adapter.sanity(bad_spec)
        with pytest.raises(FormalAdapterError, match="unsafe pair id"):
            adapter.route(bad_spec)
    assert gateway.calls == []
    assert not (root.parent / "escape-C").exists()
    assert not (root / "work").exists()
    workdir = root / "work"
    workdir.mkdir()
    target = root.parent / "sanity-target"
    target.mkdir()
    (workdir / "sanity-p1-C").symlink_to(target)
    with pytest.raises(FormalAdapterError, match="already exists"):
        adapter.sanity(spec)
    assert gateway.calls == []
    assert list(target.iterdir()) == []
    base: dict[str, Any] = {
        "claim_id": "claim-1", "base_commit": "commit-1", "base_snapshot": "snap-1",
        "block": "block-1", "inputs": ("input-1",), "required_drc": 4, "repeat": 1,
        "seed": 7, "manifest": "a" * 64, "output": str(root / "booking-out"),
    }
    for bad in bad_ids:
        with pytest.raises(ValueError, match="safe pair id"):
            PairBooking(pair_id=bad, **base).validate()


def test_adapter_material_tamper_and_missing_fail_closed(tmp_path: Path) -> None:
    base_root = tmp_path.resolve()
    classes = ("script", "gds", "report", "asset")
    for index, kind in enumerate(classes):
        root = base_root / f"case-{index}"
        built = _materials(root)
        design = _design()
        spec = _spec("C", "violation", design)
        gateway = FakeGateway(expected=built.expected, reports=_reports(built))
        adapter = _adapter(built, gateway, root)
        if kind == "script":
            built.materials.scripts["C"].path.write_text("tampered-script")
        elif kind == "gds":
            built.materials.gds["C"].path.write_bytes(b"tampered-gds")
        elif kind == "report":
            built.materials.reports["C"].path.write_bytes(_RAW_CLEAN)
        else:
            deck = built.materials.assets.entries["deck"]
            assert deck.path is not None
            deck.path.write_bytes(b"tampered-deck")
        with pytest.raises(FormalAdapterError, match="digest changed"):
            adapter.install_before(spec)
        assert gateway.calls == []
    root = base_root / "case-missing"
    built = _materials(root)
    spec = _spec("C", "violation", _design())
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    adapter = _adapter(built, gateway, root)
    built.materials.gds["T"].path.unlink()
    with pytest.raises(FormalAdapterError, match="missing"):
        adapter.install_before(spec)
    assert gateway.calls == []


def test_adapter_fail_closed_on_route_sanity_normalize(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    endpoint = Endpoint(1, ((0, 0), (0, 10), (10, 10), (10, 0)))
    missing_routes = (RouteLayout(()), RouteLayout(()),
                      Extraction(endpoints=(endpoint,), require_lvs=False))
    gateway = FakeGateway(expected=built.expected, reports=_reports(built),
                          routes=missing_routes)
    adapter = _adapter(built, gateway, root)
    with pytest.raises(FormalAdapterError, match="route UNVERIFIED"):
        adapter.route(spec)
    bad_gateway = FakeGateway(expected=built.expected, reports=_reports(built),
                              sanity_ok=False)
    bad_adapter = _adapter(built, bad_gateway, root)
    with pytest.raises(FormalAdapterError, match="sanity REJECTED"):
        bad_adapter.sanity(spec)
    bad_parser = FakeGateway(expected=built.expected, reports=_reports(built),
                             parser=FakeParser(fail=True))
    parse_adapter = _adapter(built, bad_parser, root)
    with pytest.raises(FormalAdapterError, match="normalize"):
        parse_adapter.normalize(spec)


def test_adapter_install_failure_rejected(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "case"
    root.mkdir(parents=True)
    built = _materials(root)
    spec = _spec("C", "violation", _design())
    broken = replace(built.expected, klayout_version="0.99.0")
    gateway = FakeGateway(expected=broken, reports=_reports(built))
    adapter = _adapter(built, gateway, root)
    with pytest.raises(FormalAdapterError, match="install before"):
        adapter.install_before(spec)
    assert gateway.calls == [("measure_install", "before:C")]
    bad_after = replace(built.expected, network_disabled=False)
    gateway2 = FakeGateway(expected=built.expected, reports=_reports(built),
                           install_after=bad_after)
    adapter2 = _adapter(built, gateway2, root)
    assert adapter2.install_before(spec)
    with pytest.raises(FormalAdapterError, match="install after"):
        adapter2.install_after(spec)
    gateway3 = FakeGateway(expected=built.expected, reports=_reports(built))
    adapter3 = _adapter(built, gateway3, root)
    with pytest.raises(FormalAdapterError, match="missing before installation"):
        adapter3.install_after(spec)
    assert gateway3.calls == []


def test_adapter_rejects_malformed_reports_drift_and_timeouts(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    design = _design()
    spec = _spec("C", "violation", design)
    reports = _reports(built)
    bad = dict(reports)
    bad[("C", "initial")] = DrcReport("bad", "bad")
    gateway = FakeGateway(expected=built.expected, reports=bad)
    adapter = _adapter(built, gateway, root)
    adapter.normalize(spec)
    with pytest.raises(FormalAdapterError):
        adapter.initial_drc(spec)
    drifted = dict(reports)
    drifted[("C", "final")] = _drc(
        built, "C", "final", (("SPACE", "k1", 1),),
        report_sha256=built.materials.reports["C"].sha256)
    gateway2 = FakeGateway(expected=built.expected, reports=drifted)
    adapter2 = _adapter(built, gateway2, root)
    adapter2.normalize(spec)
    initial = adapter2.initial_drc(spec)
    same_report_final = adapter2.final_drc(spec, initial, "translate_x")
    assert same_report_final.report_digest == initial.report_digest
    assert same_report_final.gds_sha256 != initial.gds_sha256
    assert same_report_final.outcome == "violation"
    assert same_report_final.new_locations == ()
    assert same_report_final.new_via is False
    with pytest.raises(FormalAdapterError, match="action mismatch"):
        adapter2.final_drc(spec, initial, "move_left")
    same_gds = dict(reports)
    same_gds[("C", "final")] = _drc(
        built, "C", "final", (("SPACE", "k1", 1),),
        gds_sha256=built.materials.gds["C"].sha256)
    gateway_gds = FakeGateway(expected=built.expected, reports=same_gds)
    adapter_gds = _adapter(built, gateway_gds, root)
    adapter_gds.normalize(spec)
    initial_gds = adapter_gds.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="GDS digest did not change"):
        adapter_gds.final_drc(spec, initial_gds, "translate_x")
    timeout_gateway = FakeGateway(expected=built.expected, reports=reports,
                                  raise_at=("drc_report", "C:initial"))
    timeout_adapter = _adapter(built, timeout_gateway, root)
    timeout_adapter.normalize(spec)
    with pytest.raises(TimeoutError):
        timeout_adapter.initial_drc(spec)
    weird = dict(reports)
    weird[("C", "final")] = replace(reports[("C", "final")], hard_status="WEIRD")
    gateway3 = FakeGateway(expected=built.expected, reports=weird)
    adapter3 = _adapter(built, gateway3, root)
    adapter3.normalize(spec)
    initial3 = adapter3.initial_drc(spec)
    with pytest.raises(FormalAdapterError):
        adapter3.final_drc(spec, initial3, "translate_x")
    bad_def = dict(reports)
    bad_def[("C", "final")] = replace(reports[("C", "final")], rule_bundle="other")
    gateway4 = FakeGateway(expected=built.expected, reports=bad_def)
    adapter4 = _adapter(built, gateway4, root)
    adapter4.normalize(spec)
    initial4 = adapter4.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="definition mismatch"):
        adapter4.final_drc(spec, initial4, "translate_x")
    bad_deck = dict(reports)
    bad_deck[("C", "final")] = replace(reports[("C", "final")], deck_sha256="0" * 64)
    gateway5 = FakeGateway(expected=built.expected, reports=bad_deck)
    adapter5 = _adapter(built, gateway5, root)
    adapter5.normalize(spec)
    initial5 = adapter5.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="deck mismatch"):
        adapter5.final_drc(spec, initial5, "translate_x")
    empty_hard = dict(reports)
    empty_hard[("C", "final")] = replace(reports[("C", "final")], hard_items=())
    gateway6 = FakeGateway(expected=built.expected, reports=empty_hard)
    adapter6 = _adapter(built, gateway6, root)
    adapter6.normalize(spec)
    initial6 = adapter6.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="hard items"):
        adapter6.final_drc(spec, initial6, "translate_x")
    contradict = dict(reports)
    contradict[("C", "final")] = replace(
        reports[("C", "final")], hard_status="PASSED",
        hard_items=_hard_items("REJECTED", ("objects",)))
    gateway7 = FakeGateway(expected=built.expected, reports=contradict)
    adapter7 = _adapter(built, gateway7, root)
    adapter7.normalize(spec)
    initial7 = adapter7.initial_drc(spec)
    with pytest.raises(FormalAdapterError, match="contradicts"):
        adapter7.final_drc(spec, initial7, "translate_x")
    initial_mismatch = dict(reports)
    initial_mismatch[("C", "initial")] = _drc(
        built, "C", "initial", (("SPACE", "k2", 1),))
    gateway8 = FakeGateway(expected=built.expected, reports=initial_mismatch)
    adapter8 = _adapter(built, gateway8, root)
    adapter8.normalize(spec)
    with pytest.raises(FormalAdapterError, match="normalized positions"):
        adapter8.initial_drc(spec)


def test_adapter_g2_clean_side_binding_and_unverified(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    root = base / "clean"
    root.mkdir(parents=True)
    built = _materials(root, raw={"T": _RAW_CLEAN})
    design = _design(initial=("violation", "clean"), expected=("violation", "clean"))
    reports = _reports(built, design=design)
    reports[("T", "initial")] = replace(reports[("T", "initial")], markers=())
    reports[("T", "final")] = replace(reports[("T", "final")], markers=())
    gateway = FakeGateway(expected=built.expected, reports=reports,
                          parsers={"T": FakeParser(rules={})})
    adapter = _adapter(built, gateway, root)
    spec_c = _spec("C", "violation", design)
    spec_t = _spec("T", "clean", design)
    for spec in (spec_c, spec_t):
        adapter.normalize(spec)
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    final_c = adapter.final_drc(spec_c, initial_c, "translate_x")
    final_t = adapter.final_drc(spec_t, initial_t, "translate_x")
    assert initial_t.outcome == "clean" and final_t.outcome == "clean"
    assert adapter.g2(spec_c, initial_c, final_c) == "REJECTED"
    assert adapter.g2(spec_t, initial_t, final_t) == "ADVANCE"
    new_bad = dict(reports)
    new_bad[("T", "final")] = _drc(built, "T", "final", (("SPACE", "k1", 1),),
                                   design=design)
    gateway_bad = FakeGateway(expected=built.expected, reports=new_bad,
                              parsers={"T": FakeParser(rules={})})
    adapter_bad = _adapter(built, gateway_bad, root)
    adapter_bad.normalize(spec_t)
    initial_tb = adapter_bad.initial_drc(spec_t)
    final_tb = adapter_bad.final_drc(spec_t, initial_tb, "translate_x")
    assert adapter_bad.g2(spec_t, initial_tb, final_tb) == "REJECTED"
    forged_final = replace(final_c, report_digest="0" * 64)
    with pytest.raises(FormalAdapterError, match="binding mismatch"):
        adapter.g2(spec_c, initial_c, forged_final)
    forged_initial = replace(initial_c, gds_sha256="0" * 64)
    with pytest.raises(FormalAdapterError, match="binding mismatch"):
        adapter.g2(spec_c, forged_initial, final_c)
    forged_stage = replace(final_c, stage="initial")
    with pytest.raises(FormalAdapterError, match="stage binding"):
        adapter.g2(spec_c, initial_c, forged_stage)
    gateway_early = FakeGateway(expected=built.expected, reports=reports)
    adapter_early = _adapter(built, gateway_early, root)
    adapter_early.normalize(spec_c)
    initial_e = adapter_early.initial_drc(spec_c)
    with pytest.raises(FormalAdapterError, match="missing stored"):
        adapter_early.g2(spec_c, initial_e, final_c)
    root2 = base / "unv"
    root2.mkdir()
    built2 = _materials(root2)
    design2 = _design()
    spec2 = _spec("C", "violation", design2)
    reports2 = _reports(built2, design=design2)
    reports2[("C", "final")] = _drc(
        built2, "C", "final", (("SPACE", "k1", 1),), design=design2,
        hard_status="UNVERIFIED", reason="hard checks incomplete",
        hard_items=_hard_items("UNVERIFIED", ("protection",)))
    gateway2 = FakeGateway(expected=built2.expected, reports=reports2)
    adapter2 = _adapter(built2, gateway2, root2)
    adapter2.normalize(spec2)
    initial2 = adapter2.initial_drc(spec2)
    final2 = adapter2.final_drc(spec2, initial2, "translate_x")
    assert final2.status == "UNVERIFIED"
    assert adapter2.g2(spec2, initial2, final2) == "UNVERIFIED"
    reports3 = _reports(built2, design=design2)
    reports3[("C", "final")] = _drc(
        built2, "C", "final", (("SPACE", "k1", 1),), design=design2,
        hard_status="INVALID", reason="report parse failure")
    gateway3 = FakeGateway(expected=built2.expected, reports=reports3)
    adapter3 = _adapter(built2, gateway3, root2)
    adapter3.normalize(spec2)
    initial3 = adapter3.initial_drc(spec2)
    final3 = adapter3.final_drc(spec2, initial3, "translate_x")
    assert adapter3.g2(spec2, initial3, final3) == "INVALID"


def test_adapter_new_via_multiplicity_and_site(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    for index, final_markers in enumerate((
            (("VIA", "k1", 2),),
            (("VIA", "k1", 1), ("VIA", "k2", 1)))):
        root = base / f"via-{index}"
        root.mkdir(parents=True)
        built = _materials(root, raw={"C": _RAW_VIA})
        design = _design()
        reports = _reports(built)
        reports[("C", "initial")] = _drc(built, "C", "initial", (("VIA", "k1", 1),))
        reports[("C", "final")] = _drc(built, "C", "final", final_markers)
        via_parser = FakeParser(rules={"VIA": {"violations": [{"type": "via"}],
                                               "violation_count": 1}})
        gateway = FakeGateway(expected=built.expected, reports=reports,
                              parsers={"C": via_parser})
        adapter = _adapter(built, gateway, root)
        spec = _spec("C", "violation", design)
        adapter.normalize(spec)
        initial = adapter.initial_drc(spec)
        assert initial.markers == ("VIA:k1:1",)
        final = adapter.final_drc(spec, initial, "translate_x")
        assert final.new_via is True
        assert adapter.g2(spec, initial, final) == "REJECTED"
    root = base / "not-via"
    root.mkdir()
    built = _materials(root)
    design = _design()
    reports = _reports(built)
    reports[("C", "final")] = _drc(
        built, "C", "final", (("SPACE", "k1", 1), ("SPACE", "k2", 1)))
    gateway = FakeGateway(expected=built.expected, reports=reports)
    adapter = _adapter(built, gateway, root)
    spec = _spec("C", "violation", design)
    adapter.normalize(spec)
    initial = adapter.initial_drc(spec)
    final = adapter.final_drc(spec, initial, "translate_x")
    assert final.new_via is False
    root_ret = base / "via-retained"
    root_ret.mkdir()
    built_ret = _materials(root_ret, raw={"C": _RAW_VIA})
    reports_ret = _reports(built_ret)
    reports_ret[("C", "initial")] = _drc(
        built_ret, "C", "initial", (("VIA", "k1", 1),))
    reports_ret[("C", "final")] = _drc(
        built_ret, "C", "final", (("VIA", "k1", 1),))
    via_parser_ret = FakeParser(rules={"VIA": {"violations": [{"type": "via"}],
                                               "violation_count": 1}})
    gateway_ret = FakeGateway(expected=built_ret.expected, reports=reports_ret,
                              parsers={"C": via_parser_ret})
    adapter_ret = _adapter(built_ret, gateway_ret, root_ret)
    adapter_ret.normalize(spec)
    initial_ret = adapter_ret.initial_drc(spec)
    final_ret = adapter_ret.final_drc(spec, initial_ret, "translate_x")
    assert final_ret.new_via is False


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
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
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
    reports = _reports(built)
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
