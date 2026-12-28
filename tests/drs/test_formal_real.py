"""Offline tests for the real Block5 formal package, add path and target window."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from rsi_eda.block.environment import Installation
from rsi_eda.core.geometry import Interval
from rsi_eda.drs import formal_real
from rsi_eda.drs.formal_adapter import (
    AdapterGrant,
    DrcReport,
    FormalAdapter,
    FormalAdapterError,
    MaterialFile,
)
from rsi_eda.drs.formal_booking import FormalLedger, book_pair
from rsi_eda.drs.formal_model import (
    FormalFreeze,
    FormalPolicy,
    FormalVerdict,
    PairBooking,
    freeze_manifest,
    marker_bbox,
    marker_in_window,
    select_target_markers,
    target_stage_outcome,
)
from rsi_eda.drs.formal_run import (
    close_formal,
    judge_formal_pair,
    replay_formal,
    restore_formal,
    run_formal_drs,
)
from rsi_eda.drs.formal_runtime import BOUNDARIES, FormalSideSpec, FormalStageResult
from rsi_eda.drs.formal_settlement import FormalLearn, formal_add_revision, settle_formal
from rsi_eda.drs.formal_source import (
    load_claim_registration,
    load_formal_prefix,
    registration_digest,
)
from rsi_eda.drs.formal_validation import (
    FormalP09Plan,
    FormalRetrievalQuery,
    FormalSnapshotPin,
    MemoryFormalRetrieval,
    RescoreRequest,
    RescoreResult,
    formal_scope,
)
from rsi_eda.memory.coordinator import CoordinatorPolicy
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceRecord,
)
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot as verify_snapshot_ref
from rsi_eda.memory.writer import WriterPolicy
from .test_formal_adapter import FakeGateway, _drc, _materials, _spec
from .test_formal_p99 import _design

GENESIS_EVIDENCE = "e" * 64
ADD_REFS = ("evidence-00021", "evidence-00022")
_ADD_BYTES = {
    ("C", "initial_gds"): b"add-init-gds-C",
    ("C", "final_gds"): b"add-final-gds-C",
    ("C", "initial_report"): b"add-init-rep-C",
    ("C", "final_report"): b"add-final-rep-C",
    ("T", "initial_gds"): b"add-init-gds-T",
    ("T", "final_gds"): b"add-final-gds-T",
    ("T", "initial_report"): b"add-init-rep-T",
    ("T", "final_report"): b"add-final-rep-T",
}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _marker_key(x: int, y: int) -> str:
    return json.dumps({"bbox": [x, y, x + 10, y + 10], "type": "polygon"},
                      sort_keys=True)


class _TargetGateway(FakeGateway):
    pass


def _target_adapter(tmp_path: Path) -> tuple[FormalAdapter, Path]:
    root = tmp_path.resolve() / "case"
    root.mkdir(parents=True)
    design = replace(
        _design(), target_rule="SPACE",
        window=(0, 0, 100, 100), initial=("clean", "clean"),
        expected=("clean", "violation"), exclusive_lower=False)
    design.validate()
    background = tuple(("SPACE", _marker_key(200 + i * 20, 200), 1)
                       for i in range(68))
    target = ("SPACE", _marker_key(10, 10), 1)
    items = "".join(
        "<item><category>'SPACE'</category><values>"
        f"<value>{key}</value></values></item>"
        for _, key, _ in background)
    raw = (
        "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
        "<categories><category><name>'SPACE'</name></category></categories>"
        f"<items>{items}</items></report-database>").encode()
    built = _materials(root, raw={"C": raw, "T": raw})
    reports = {
        ("C", "initial"): _drc(built, "C", "initial", background,
                               design=design),
        ("T", "initial"): _drc(built, "T", "initial", background,
                               design=design),
        ("C", "final"): _drc(built, "C", "final", background, design=design),
        ("T", "final"): _drc(built, "T", "final", (*background, target),
                             design=design),
    }
    # _drc helper predates target fields; supply them explicitly.
    reports = {
        key: replace(report, target_rule="SPACE", window=(0, 0, 100, 100))
        for key, report in reports.items()}
    from .test_formal_adapter import FakeParser

    class TargetParser(FakeParser):
        def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                           design_type: str) -> dict[str, Any]:
            _ = parsed, case_name, design_type
            return {"rules": {"SPACE": {
                "violations": [{"key": key} for _, key, _ in background],
                "violation_count": len(background)}}, "total_violations": len(background)}

        def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
            return str(violation["key"])

    gateway = FakeGateway(expected=built.expected, reports=reports,
                          parser=TargetParser())
    adapter = FormalAdapter(
        gateway, AdapterGrant(_adapter_manifest(), "rt-offline-approval", (root,)),
        built.materials)
    return adapter, root


def _adapter_manifest() -> Any:
    return freeze_manifest("rt-offline-approval", BOUNDARIES, "a" * 64,
                           "b" * 64, "c" * 64)


def test_target_window_outcome_and_adapter_g2() -> None:
    design = replace(
        _design(), target_rule="V2.M3.EN.2",
        window=(3000, 3150, 3160, 3330), initial=("clean", "clean"),
        expected=("clean", "violation"), exclusive_lower=False)
    design.validate()
    background = tuple(
        ("M1.S.2", json.dumps({"bbox": [i * 40, 200, i * 40 + 10, 210],
                               "type": "polygon"}, sort_keys=True), 1)
        for i in range(68))
    target = ("V2.M3.EN.2", json.dumps(
        {"bbox": [3076, 3204, 3076, 3276], "type": "edge"},
        sort_keys=True), 1)
    assert marker_bbox(target[1]) == (3076, 3204, 3076, 3276)
    assert marker_in_window(target[1], design.window or (0, 0, 0, 0))
    assert marker_bbox("not-json") is None
    assert select_target_markers(design.target_rule, design.window,
                                 (*background, target)) == (target,)
    assert target_stage_outcome(design, None, background) == ("clean", 0, 0, 0)
    initial = target_stage_outcome(design, None, background)
    final_t = target_stage_outcome(design, background, (*background, target))
    assert final_t == ("violation", 0, 1, 0)
    final_c = target_stage_outcome(design, background, background)
    assert final_c == ("clean", 0, 0, 0)
    default = _design()
    assert target_stage_outcome(default, None, background)[0] == "violation"
    assert target_stage_outcome(default, background, ())[0] == "clean"
    for bad in (
        replace(default, window=(0, 0, 10, 10)),
        replace(default, target_rule="X", window=(10, 0, 0, 10)),
        replace(default, target_rule="X", window=cast(Any, (0, 0, 1))),
    ):
        with pytest.raises(ValueError):
            bad.validate()


def test_target_window_adapter_outcome_and_full_g2(tmp_path: Path) -> None:
    adapter, _ = _target_adapter(tmp_path)
    design = replace(
        _design(), target_rule="SPACE",
        window=(0, 0, 100, 100), initial=("clean", "clean"),
        expected=("clean", "violation"), exclusive_lower=False)
    spec_c = _spec("C", "clean", design)
    spec_t = _spec("T", "violation", design)
    for spec in (spec_c, spec_t):
        assert adapter.install_before(spec)
        assert adapter.route(spec)
        assert adapter.normalize(spec)
        assert adapter.sanity(spec) == "clean"
        assert adapter.install_after(spec)
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    assert initial_c.outcome == "clean" and initial_c.initial_target_count == 0
    assert len(initial_c.markers) == 68 and len(initial_t.markers) == 68
    final_c = adapter.final_drc(spec_c, initial_c, "translate_x")
    final_t = adapter.final_drc(spec_t, initial_t, "translate_x")
    assert final_c.outcome == "clean" and final_c.target_new_count == 0
    assert len(final_c.markers) == 68
    assert final_t.outcome == "violation"
    assert final_t.target_new_count == 1 and final_t.target_remaining_count == 0
    assert len(final_t.markers) == 69
    assert final_t.new_locations and "SPACE:" in final_t.new_locations[0]
    assert adapter.g2(spec_c, initial_c, final_c) == "REJECTED"
    assert adapter.g2(spec_t, initial_t, final_t) == "REJECTED"


class _DynamicGateway(FakeGateway):
    def __init__(self, *, expected: Installation,
                 reports: Mapping[tuple[str, str], DrcReport],
                 dynamic_bytes: Mapping[str, bytes]) -> None:
        super().__init__(expected=expected, reports=reports)
        self.dynamic_bytes = dict(dynamic_bytes)
        self.sealed_paths: dict[str, Path] = {}
        self.dynamic_paths: dict[str, Path] = {}

    def drc_report(self, request: FormalSideSpec, stage: str, action: str
                   ) -> DrcReport:
        report = super().drc_report(request, stage, action)
        if stage == "initial":
            path = request_side_report_path(self, request.side)
            path.write_bytes(self.dynamic_bytes[request.side])
            self.sealed_paths[request.side] = path
        return report


def request_side_report_path(gateway: _DynamicGateway, side: str) -> Path:
    return gateway.dynamic_paths[side]


def test_dynamic_initial_report_sealing_and_tamper(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    built = _materials(root)
    from .test_formal_adapter import _RAW

    dynamic_dir = root / "dynamic"
    dynamic_dir.mkdir()
    dynamic_paths = {side: dynamic_dir / f"{side}.lyrpt" for side in ("C", "T")}
    bytes_by_side = {side: _RAW for side in ("C", "T")}
    design = _design()
    materials = replace(
        built.materials,
        reports={side: MaterialFile(dynamic_paths[side], "") for side in ("C", "T")},
        dynamic_reports=True)
    # A prefilled digest is rejected before any gateway call.
    with pytest.raises(PermissionError, match="prefilled"):
        FormalAdapter(
            _TargetGateway(expected=built.expected, reports={}),
            AdapterGrant(_adapter_manifest(), "rt-offline-approval", (root,)),
            replace(materials, reports={
                "C": MaterialFile(dynamic_paths["C"], "0" * 64),
                "T": MaterialFile(dynamic_paths["T"], "")}))
    reports = {
        ("C", "initial"): DrcReport(
            materials.gds["C"].sha256 or "", _sha(bytes_by_side["C"]),
            markers=(("SPACE", "k1", 1),),
            hard_items=_hard_items(), rule_bundle=design.rule_bundle,
            unit=design.unit, measure=design.measure,
            deck_sha256=str(materials.assets.entries["deck"].sha256)),
        ("T", "initial"): DrcReport(
            materials.gds["T"].sha256 or "", _sha(bytes_by_side["T"]),
            markers=(("SPACE", "k1", 1),),
            hard_items=_hard_items(), rule_bundle=design.rule_bundle,
            unit=design.unit, measure=design.measure,
            deck_sha256=str(materials.assets.entries["deck"].sha256)),
        ("C", "final"): DrcReport(
            _sha(b"final-gds-C"), _sha(b"final-rep-C"),
            markers=(("SPACE", "k1", 1),),
            hard_items=_hard_items(), rule_bundle=design.rule_bundle,
            unit=design.unit, measure=design.measure,
            deck_sha256=str(materials.assets.entries["deck"].sha256)),
        ("T", "final"): DrcReport(
            _sha(b"final-gds-T"), _sha(b"final-rep-T"),
            markers=(), hard_items=_hard_items(),
            rule_bundle=design.rule_bundle, unit=design.unit,
            measure=design.measure,
            deck_sha256=str(materials.assets.entries["deck"].sha256)),
    }
    gateway = _DynamicGateway(expected=built.expected, reports=reports,
                              dynamic_bytes=bytes_by_side)
    gateway.dynamic_paths = dynamic_paths
    adapter = FormalAdapter(
        gateway, AdapterGrant(_adapter_manifest(), "rt-offline-approval", (root,)),
        materials)
    spec_c = _spec("C", "violation", design)
    spec_t = _spec("T", "clean", design)
    for spec in (spec_c, spec_t):
        assert adapter.install_before(spec)
        assert adapter.route(spec)
        assert adapter.normalize(spec)
        assert adapter.sanity(spec) == "clean"
        assert adapter.install_after(spec)
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    assert dynamic_paths["C"].read_bytes() == bytes_by_side["C"]
    assert initial_c.report_digest == _sha(bytes_by_side["C"])
    assert initial_t.report_digest == _sha(bytes_by_side["T"])
    # Tampering with any sealed side is refused by every later authorization.
    dynamic_paths["T"].write_bytes(b"tampered-other-side")
    with pytest.raises(FormalAdapterError, match="dynamic initial report changed"):
        adapter.final_drc(spec_c, initial_c, "translate_x")
    dynamic_paths["T"].write_bytes(bytes_by_side["T"])
    dynamic_paths["C"].write_bytes(b"tampered")
    with pytest.raises(FormalAdapterError, match="dynamic initial report changed"):
        adapter.final_drc(spec_c, initial_c, "translate_x")
    dynamic_paths["C"].write_bytes(bytes_by_side["C"])
    final_c = adapter.final_drc(spec_c, initial_c, "translate_x")
    final_t = adapter.final_drc(spec_t, initial_t, "translate_x")
    assert final_c.outcome == "violation" and final_t.outcome == "clean"
    assert adapter.g2(spec_c, initial_c, final_c) == "REJECTED"
    assert adapter.g2(spec_t, initial_t, final_t) == "ADVANCE"


def test_dynamic_initial_report_forged_markers_rejected(tmp_path: Path) -> None:
    from .test_formal_adapter import _RAW

    root = tmp_path.resolve()
    built = _materials(root)
    dynamic_dir = root / "dynamic"
    dynamic_dir.mkdir()
    paths = {side: dynamic_dir / f"{side}.lyrpt" for side in ("C", "T")}
    design = _design()
    materials = replace(
        built.materials,
        reports={side: MaterialFile(paths[side], "") for side in ("C", "T")},
        dynamic_reports=True)
    reports = {
        (side, "initial"): DrcReport(
            materials.gds[side].sha256 or "", _sha(_RAW), markers=(),
            hard_items=_hard_items(), rule_bundle=design.rule_bundle,
            unit=design.unit, measure=design.measure,
            deck_sha256=str(materials.assets.entries["deck"].sha256))
        for side in ("C", "T")}
    gateway = _DynamicGateway(expected=built.expected, reports=reports,
                              dynamic_bytes={"C": _RAW, "T": _RAW})
    gateway.dynamic_paths = paths
    adapter = FormalAdapter(
        gateway, AdapterGrant(_adapter_manifest(), "rt-offline-approval", (root,)),
        materials)
    spec = _spec("C", "violation", design)
    assert adapter.install_before(spec)
    assert adapter.route(spec)
    assert adapter.normalize(spec)
    assert adapter.sanity(spec) == "clean"
    assert adapter.install_after(spec)
    with pytest.raises(FormalAdapterError,
                       match="markers differ from normalized positions"):
        adapter.initial_drc(spec)


def test_block5_c_arm_static_materials_and_action_plan(tmp_path: Path) -> None:
    if not (formal_real.BENCH / "testcase/asap7/block/layout_script/Block5.py").is_file():
        pytest.skip("official BENCH not present")
    script_path = formal_real.BENCH / "testcase/asap7/block/layout_script/Block5.py"
    gds_path = formal_real.BENCH / "testcase/asap7/block/gds/Block5.gds"
    sanity_path = formal_real.BENCH / "evaluator/sanity_check.py"
    original_script = script_path.read_text()
    assert _sha(original_script.encode()) == formal_real.C_SCRIPT_SOURCE
    original_gds = gds_path.read_bytes()
    assert _sha(original_gds) == formal_real.G03_INPUT_DIGEST
    c_script = formal_real.c_initial_script(original_script)
    assert c_script != original_script
    assert "pya.Vector(2900, 3240)" in c_script
    assert formal_real._C_SCRIPT_TARGET not in c_script
    assert formal_real.target_reserve(original_script) == 0
    assert formal_real.target_reserve(c_script) == 4
    t_geom = formal_real.static_geometry(original_script)
    c_geom = formal_real.static_geometry(c_script)
    assert t_geom["shapes"]["p893"] == c_geom["shapes"]["p893"]
    assert isinstance(t_geom["v2"], list) and isinstance(c_geom["v2"], list)
    c_v2_right = max(item[4] for item in c_geom["v2"])
    t_v2_right = max(item[4] for item in t_geom["v2"])
    assert c_v2_right - t_v2_right == 4
    c_gds = formal_real.c_initial_gds(original_gds)
    assert c_gds != original_gds and len(c_gds) == len(original_gds)
    assert _sha(c_gds) != _sha(original_gds)
    target_before = [(pos, length, rt, dt, data)
                     for pos, length, rt, dt, data in formal_real._gds_records(original_gds)]
    target_after = [(pos, length, rt, dt, data)
                    for pos, length, rt, dt, data in formal_real._gds_records(c_gds)]
    changed = [(a, b) for a, b in zip(target_before, target_after, strict=True)
               if a != b]
    assert len(changed) == 1
    assert changed[0][1][4] == (2900).to_bytes(4, "big") + (3240).to_bytes(4, "big")
    design = formal_real.design()
    design.validate()
    assert design.pair_id == formal_real.PAIR_ID
    assert design.variable == formal_real.VARIABLE
    assert design.measure == (0, 4) and design.scope == Interval(0, 4)
    assert design.unit == "DBU" and design.tolerance == 0
    assert design.target_rule == formal_real.TARGET_RULE
    assert formal_real.DECK_SHA in design.rule_bundle
    factory = formal_real.action_plan_factory(
        {"C": tmp_path / "c.py", "T": tmp_path / "t.py"}, sanity_path)
    (tmp_path / "c.py").write_text(c_script)
    (tmp_path / "t.py").write_text(original_script)
    for side, expected_file in (("C", tmp_path / "c.py"),
                                ("T", tmp_path / "t.py")):
        spec = FormalSideSpec(
            cast(Literal["C", "T"], side), formal_real.PAIR_ID, "0" * 64,
            "1" * 64, "clean", "clean",
            formal_real.ACTION, formal_real.RULE_BUNDLE, "DBU", (0, 4),
            design.derived, "Block5", (formal_real.G03_INPUT_DIGEST,), 7,
            formal_real.CLAIM_ID, design)
        permits, draft = factory(spec, formal_real.ACTION)
        assert len(permits) == 1 and permits[0].allowed
        assert permits[0].action.kind == "move_edge"
        assert permits[0].action.delta == 4
        assert permits[0].action.edge is not None
        assert permits[0].source is not None
        assert permits[0].source.polygon == "p893"
        assert len(draft.actions) == 1
        assert draft.actions[0].kind == "move_edge"
        assert expected_file.is_file()
    with pytest.raises(ValueError):
        factory(spec, "move_edge:other:right:4")


def _hard_items() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    from .test_formal_adapter import HARD_NAMES

    return tuple((name, "PASSED", ()) for name in HARD_NAMES)


def _v8_prefix() -> Any:
    return load_formal_prefix(formal_real.V8_PREFIX, formal_real.V8_DIGEST,
                              formal_real.V8_INDEX_SHA)


def _add_world(root: Path, *, invariant_control: bool = False) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    prefix = _v8_prefix()
    design = formal_real.design()
    evidence = root / "evidence.txt"
    evidence.write_bytes(b"g03-real-v5 frozen evidence")
    evidence_digest = _sha(evidence.read_bytes())
    binding = asdict(prefix.binding())
    doc = formal_real.claim_registration_doc(
        binding, ((str(evidence.resolve()), evidence_digest),))
    reg_path = root / "claims.json"
    reg_path.write_text(json.dumps(doc, sort_keys=True))
    policy = FormalPolicy(allow_add=True, learn_refuted=True)
    registration = load_claim_registration(reg_path, prefix, policy)
    claim = registration.claims[0]
    reg_digest = registration_digest(registration)
    manifest = freeze_manifest(
        formal_real.AUTHORIZATION, BOUNDARIES, prefix.prefix.digest,
        prefix.index_sha, reg_digest)
    freeze = FormalFreeze(
        prefix_digest=prefix.prefix.digest, index_sha=prefix.index_sha,
        commit=str(prefix.prefix.state["commit"]),
        snapshot=str(prefix.prefix.state["snapshot"]["sha256"]),
        registration_sha256=reg_digest, manifest_digest=manifest.digest,
        permits=formal_real.claim_permits(),
        authorization=formal_real.AUTHORIZATION,
        p09_evidence=GENESIS_EVIDENCE)
    output = (root / "run").resolve()
    booking = PairBooking(
        pair_id=formal_real.PAIR_ID, claim_id=formal_real.CLAIM_ID,
        base_commit=str(prefix.prefix.state["commit"]),
        base_snapshot=str(prefix.prefix.state["snapshot"]["sha256"]),
        block="Block5", inputs=(formal_real.G03_INPUT_DIGEST,),
        required_drc=4, repeat=1, seed=7, manifest=manifest.digest,
        output=str(output))
    probe = FormalLedger(10)
    reserved = book_pair(registration, booking, manifest, policy, probe,
                         prefix=prefix)
    assert reserved.status == "RESERVED"
    archive = EvidenceArchive(root / "archive")
    permits = (
        LearningPermit(formal_real.SEAL_ID, ("selection", "learn", "dispute"), True),
        LearningPermit(formal_real.PAIR_ID, ("learn", "dispute"), True),
        *(LearningPermit(ref, ("learn",), True) for ref in ADD_REFS),
    )
    settlement_policy = SettlementPolicy(
        publisher="publisher",
        writer=WriterPolicy(registered=("publisher",), lock_timeout_ms=100),
        coordinator=CoordinatorPolicy(), registry=formal_real.memory_registry(design),
        archive=archive, permits=permits)
    for index, side in enumerate(("C", "T")):
        g2 = ("ADVANCE" if side == "C" and not invariant_control else "REJECTED")
        outcome = "succeeded" if g2 == "ADVANCE" else "failed"
        initial_gds = _ADD_BYTES[(side, "initial_gds")]
        final_gds = _ADD_BYTES[(side, "final_gds")]
        report = (_ADD_BYTES[(side, "initial_report")]
                  if invariant_control and side == "C"
                  else _ADD_BYTES[(side, "final_report")])
        record = EvidenceRecord(
            evidence_id=ADD_REFS[index], run_id=reserved.identity,
            task_id=formal_real.PAIR_ID, revision=0, attempt_id=0,
            origin="drs", split="development", formal=True, sealed=True,
            input=ArtifactRef("input", _sha(initial_gds)),
            candidate=ArtifactRef("candidate", _sha(final_gds)),
            report=ArtifactRef("report", _sha(report)),
            rule_bundle=formal_real.RULE_BUNDLE, action=formal_real.ACTION,
            interval=(0, 4), unit="DBU", hard_status="PASSED", outcome=outcome)
        archive.seal(record, {"input": initial_gds, "candidate": final_gds,
                              "report": report})
    scope = formal_scope(claim, design)
    revision = formal_add_revision(claim, design, scope, ADD_REFS)
    learn = FormalLearn(archive, settlement_policy, ADD_REFS, revision)
    runtime: Any = (_InvariantAddRuntime() if invariant_control
                    else _AddRuntime())
    state = prefix.prefix.state
    source_memory = Path(str(state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    registry = formal_real.memory_registry(design)
    old_pin = FormalSnapshotPin(
        source_memory, old_pointer.commit_id, old_pointer.snapshot_id,
        old_pointer.sha256, registry)
    new_pin = FormalSnapshotPin(
        (output / "memory").resolve(), "", "", "", registry)
    cases = formal_real.independent_cases(reg_digest, GENESIS_EVIDENCE)
    plan = FormalP09Plan(
        scope=scope, query=FormalRetrievalQuery(old_pin, new_pin),
        retrieval=MemoryFormalRetrieval(), cases=cases,
        frozen_evidence=GENESIS_EVIDENCE, rescorer=_AddScorer(),
        post_publish=True)
    return {
        "prefix": prefix, "design": design, "claim": claim,
        "registration": registration, "policy": policy,
        "manifest": manifest, "freeze": freeze, "booking": booking,
        "output": output, "learn": learn, "runtime": runtime, "scope": scope,
        "revision": revision, "plan": plan, "reg_digest": reg_digest,
        "source_memory": source_memory, "old_pointer": old_pointer,
        "identity": reserved.identity,
    }


class _AddScorer:
    def score(self, request: RescoreRequest) -> RescoreResult:
        assert request.evidence_digest == GENESIS_EVIDENCE
        assert len(request.rows) == 2
        return RescoreResult("ok", "0.25", "b" * 64)


class _AddRuntime:
    def install_before(self, request: FormalSideSpec) -> str:
        return "identity"

    def install_after(self, request: FormalSideSpec) -> str:
        return "identity"

    def route(self, request: FormalSideSpec) -> str:
        return "routed"

    def normalize(self, request: FormalSideSpec) -> str:
        return "normalized"

    def sanity(self, request: FormalSideSpec) -> str:
        return "clean"

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        return FormalStageResult(
            request.side, "initial", "ADMITTED",
            _sha(_ADD_BYTES[(request.side, "initial_report")]),
            _sha(_ADD_BYTES[(request.side, "initial_gds")]),
            outcome="clean", rule_bundle=formal_real.RULE_BUNDLE, unit="DBU",
            measure=(0, 4), target_rule=formal_real.TARGET_RULE,
            initial_target_count=0, target_remaining_count=0)

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        violation = request.side == "T"
        marker = "V2.M3.EN.2:" + _marker_key(3076, 3204) + ":1"
        return FormalStageResult(
            request.side, "final", "REPORTED",
            _sha(_ADD_BYTES[(request.side, "final_report")]),
            _sha(_ADD_BYTES[(request.side, "final_gds")]),
            action_digest=_sha(action.encode()), hard_status="PASSED",
            outcome="violation" if violation else "clean",
            rule_bundle=formal_real.RULE_BUNDLE, unit="DBU", measure=(0, 4),
            markers=(marker,) if violation else (), new_via=False,
            target_rule=formal_real.TARGET_RULE,
            initial_target_count=0, target_new_count=1 if violation else 0,
            target_remaining_count=0,
            new_locations=(marker,) if violation else ())

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        return "ADVANCE" if request.side == "C" else "REJECTED"


OUTSIDE_MARKER = "V2.M3.EN.2:" + _marker_key(2720, 3204) + ":1"
INSIDE_MARKER = "V2.M3.EN.2:" + _marker_key(3076, 3204) + ":1"


class _InvariantAddRuntime(_AddRuntime):
    """C final report/markers equal initial (VIA-cell M3 union masks edit)."""

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        return FormalStageResult(
            request.side, "initial", "ADMITTED",
            _sha(_ADD_BYTES[(request.side, "initial_report")]),
            _sha(_ADD_BYTES[(request.side, "initial_gds")]),
            outcome="clean", rule_bundle=formal_real.RULE_BUNDLE, unit="DBU",
            measure=(0, 4), markers=(OUTSIDE_MARKER,),
            target_rule=formal_real.TARGET_RULE, initial_target_count=0,
            target_new_count=0, target_remaining_count=0)

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        violation = request.side == "T"
        report = (_ADD_BYTES[(request.side, "final_report")] if violation
                  else _ADD_BYTES[(request.side, "initial_report")])
        markers = ((OUTSIDE_MARKER, INSIDE_MARKER) if violation
                   else (OUTSIDE_MARKER,))
        return FormalStageResult(
            request.side, "final", "REPORTED", _sha(report),
            _sha(_ADD_BYTES[(request.side, "final_gds")]),
            action_digest=_sha(action.encode()), hard_status="PASSED",
            outcome="violation" if violation else "clean",
            rule_bundle=formal_real.RULE_BUNDLE, unit="DBU", measure=(0, 4),
            markers=markers, new_via=False,
            target_rule=formal_real.TARGET_RULE, initial_target_count=0,
            target_new_count=1 if violation else 0,
            target_remaining_count=0,
            new_locations=(INSIDE_MARKER,) if violation else ())

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        return "REJECTED"


def test_formal_add_path_publish_and_p09_miss_hit_exclude(tmp_path: Path) -> None:
    world = _add_world(tmp_path / "add")
    before = read_pointer(ObjectStore(world["source_memory"]))
    result = run_formal_drs(
        world["prefix"], world["registration"], world["design"],
        world["booking"], world["manifest"], world["policy"],
        world["runtime"], FormalLedger(10), world["output"],
        freeze=world["freeze"], learn=world["learn"], p09=world["plan"],
        published=("evt-add-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.receipt.status == "PUBLISHED"
    assert result.pending == ""
    assert result.check is not None and result.check.passed
    assert result.check.rescore == "0.25" and result.check.rescore_audit == "b" * 64
    assert result.hits == ("g07-ind-positive-reserve4",)
    assert result.excluded == ("g07-ind-negative-reserve0",)
    assert result.p09_plan_digest and len(result.p09_plan_digest) == 64
    assert read_pointer(ObjectStore(world["source_memory"])) == before
    private = ObjectStore(world["output"] / "memory")
    pointer = read_pointer(private)
    assert pointer.commit_id == result.receipt.commit_id
    snapshot = verify_snapshot_ref(
        private, SnapshotRef(pointer.snapshot_id, pointer.sha256),
        formal_real.memory_registry(world["design"]))
    assert [entry.experience_id for entry in snapshot.entries] == [
        world["scope"].experience_id]
    assert snapshot.entries[0].revision == 1
    row = json.loads(result.index.read_bytes())
    assert row["learn"]["published"] is True
    assert row["learn"]["replay"]["ok"] is True
    assert row["p09"]["evidence"] == GENESIS_EVIDENCE
    assert row["p09"]["scope"]["add"] is True
    assert row["p09"]["scope"]["old_revision"] == 0
    assert row["p09"]["scope"]["new_revision"] == 1
    close_formal(world["output"], world["prefix"])
    restored = restore_formal(world["output"] / "anchor.json", world["prefix"])
    assert restored.p09_plan_digest == result.p09_plan_digest
    assert replay_formal(world["output"] / "anchor.json", world["prefix"]).ok


def test_formal_add_registration_requires_policy_add_and_async_permit(
        tmp_path: Path) -> None:
    prefix = _v8_prefix()
    evidence = tmp_path / "evidence.txt"
    evidence.write_bytes(b"evidence")
    digest = _sha(evidence.read_bytes())
    binding = asdict(prefix.binding())
    doc = formal_real.claim_registration_doc(
        binding, ((str(evidence.resolve()), digest),))
    reg_path = tmp_path / "claims.json"
    reg_path.write_text(json.dumps(doc, sort_keys=True))
    with pytest.raises(ValueError, match="opening revision required"):
        load_claim_registration(reg_path, prefix, FormalPolicy())
    no_add = json.loads(json.dumps(doc))
    no_add["claims"][0]["authorization"] = "no-special-token"
    reg_path.write_text(json.dumps(no_add, sort_keys=True))
    with pytest.raises(ValueError, match="opening revision required"):
        load_claim_registration(reg_path, prefix, FormalPolicy(allow_add=True))
    sync = json.loads(json.dumps(doc))
    sync["claims"][0]["permits"][0]["async_transfer"] = False
    reg_path.write_text(json.dumps(sync, sort_keys=True))
    with pytest.raises(ValueError, match="not permitted"):
        load_claim_registration(reg_path, prefix, FormalPolicy(allow_add=True))
    only_selection = json.loads(json.dumps(doc))
    only_selection["claims"][0]["permits"][0]["purposes"] = ["selection"]
    reg_path.write_text(json.dumps(only_selection, sort_keys=True))
    loaded = load_claim_registration(reg_path, prefix,
                                     FormalPolicy(allow_add=True))
    assert loaded.claims[0].opening_revision is None
    # Direct settle without the add policy stays a controlled pending row.
    world = _add_world(tmp_path / "world")
    pending = settle_formal(
        world["prefix"], world["claim"], world["design"], world["booking"],
        "identity", FormalVerdict("REFUTED"), (
            (world["runtime"].initial_drc(
                _side_spec(world, "C")), world["runtime"].final_drc(
                _side_spec(world, "C"), world["runtime"].initial_drc(
                    _side_spec(world, "C")), world["design"].action)),
            (world["runtime"].initial_drc(
                _side_spec(world, "T")), world["runtime"].final_drc(
                _side_spec(world, "T"), world["runtime"].initial_drc(
                    _side_spec(world, "T")), world["design"].action)),
        ), world["learn"], tmp_path / "pending-out", world["freeze"],
        world["manifest"], policy=FormalPolicy(allow_add=False))
    assert pending.receipt is None
    assert "add path requires policy allow_add" in pending.pending


def _side_spec(world: dict[str, Any], side: Literal["C", "T"]
               ) -> FormalSideSpec:
    return FormalSideSpec(
        side, formal_real.PAIR_ID, "0" * 64, "1" * 64, "clean", "clean",
        formal_real.ACTION, formal_real.RULE_BUNDLE, "DBU", (0, 4),
        world["design"].derived, "Block5", (formal_real.G03_INPUT_DIGEST,), 7,
        formal_real.CLAIM_ID, world["design"])


def test_formal_independent_cases_structure() -> None:
    cases = formal_real.independent_cases("a" * 64, GENESIS_EVIDENCE)
    assert len(cases) == 2
    assert cases[0].retain and cases[0].facts.values[formal_real.VARIABLE] == 4
    assert not cases[1].retain and cases[1].facts.values[formal_real.VARIABLE] == 0
    assert cases[0].family != cases[1].family
    assert cases[0].material_id != cases[1].material_id
    for case in cases:
        assert case.registration == "a" * 64
        assert case.evidence_digest == GENESIS_EVIDENCE
        assert case.source.sealed and case.source.origin == "acceptance"
        assert case.source.split == "acceptance"
        assert case.required_observations <= tuple(case.facts.values)
    design = formal_real.design()
    assert formal_real.P09_EVIDENCE == ""
    assert design.target_rule == formal_real.TARGET_RULE


def test_gateway_dynamic_initial_report_sealed_after_d08_before_d10(
        tmp_path: Path) -> None:
    from .test_formal_gateway import (
        FakeExecutor,
        _config,
        _fixture,
        _gw_manifest,
        _prepare,
    )

    root = tmp_path.resolve() / "gw"
    built = _fixture(root)
    dynamic_dir = root / "dynamic"
    dynamic_dir.mkdir()
    dynamic_paths = {side: dynamic_dir / f"{side}.xml" for side in ("C", "T")}
    dynamic_materials = replace(
        built.materials,
        reports={side: MaterialFile(dynamic_paths[side], "") for side in ("C", "T")},
        dynamic_reports=True)
    prefilled = replace(dynamic_materials, reports={
        "C": MaterialFile(dynamic_paths["C"], "0" * 64),
        "T": MaterialFile(dynamic_paths["T"], "")})
    from rsi_eda.drs.formal_gateway import FormalToolGateway

    with pytest.raises(PermissionError, match="prefilled"):
        FormalToolGateway(
            FakeExecutor(built), AdapterGrant(_gw_manifest(), "gw-offline-approval",
                                             (root,)),
            prefilled, _config())
    executor = FakeExecutor(built)
    executor.materials = dynamic_materials
    config = _config()
    gateway = FormalToolGateway(
        executor, AdapterGrant(_gw_manifest(), "gw-offline-approval", (root,)),
        dynamic_materials, config)
    adapter = FormalAdapter(
        gateway, AdapterGrant(_gw_manifest(), "gw-offline-approval", (root,)),
        dynamic_materials)
    design = _design()
    spec_c = _spec("C", "violation", design)
    spec_t = _spec("T", "clean", design)
    for spec in (spec_c, spec_t):
        _prepare(adapter, spec)
        assert not dynamic_paths[spec.side].exists()
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    for side, stage in (("C", initial_c), ("T", initial_t)):
        assert dynamic_paths[side].is_file()
        assert _sha(dynamic_paths[side].read_bytes()) == stage.report_digest
        assert _sha(executor.initial_reports[side]) == stage.report_digest
    final_c = adapter.final_drc(spec_c, initial_c, "translate_x")
    final_t = adapter.final_drc(spec_t, initial_t, "translate_x")
    assert adapter.g2(spec_c, initial_c, final_c) == "REJECTED"
    assert adapter.g2(spec_t, initial_t, final_t) == "ADVANCE"
    assert config.ledger.balance("drc").charged == 4


def test_formal_real_package_driver_freeze_check_preview(tmp_path: Path) -> None:
    if not (formal_real.BENCH / "testcase/asap7/block/gds/Block5.gds").is_file():
        pytest.skip("official BENCH not present")
    root = (tmp_path / "pkg").resolve()
    info = formal_real.build_experiment_package(root)
    from rsi_eda.drs.formal_driver import Driver

    driver = Driver(root)
    row = driver.freeze()
    assert row["status"] == "PENDING_USER_AND_S0_APPROVALS"
    assert row["claim_status"] == "SELECTED"
    assert row["approvals_present"] is False
    assert row["formal_output_created"] is False
    request = json.loads(driver.request_path.read_bytes())
    assert request["p09"]["post_publish"] is True
    cases_sha = _sha(Path(str(request["p09"]["cases_file"]["path"])).read_bytes())
    assert request["p09"]["cases_file"]["sha256"] == cases_sha
    assert request["freeze"]["p09_evidence"] == cases_sha
    assert request["freeze"]["authorization"] == formal_real.AUTHORIZATION
    assert request["design"]["exclusive_lower"] is True
    assert request["design"]["target_rule"] == formal_real.TARGET_RULE
    assert request["design"]["window"] == list(formal_real.TARGET_WINDOW)
    assert request["adapter"]["dynamic_reports"] is True
    for side in ("C", "T"):
        assert request["adapter"]["reports"][side]["sha256"] == ""
        assert not Path(str(request["adapter"]["reports"][side]["path"])).exists()
    summary = driver.check()
    assert summary["request_sha256"] == row["request_sha256"]
    assert summary["claim_status"] == "SELECTED"
    assert driver.preview() == summary
    assert not Path(str(info["root"]), "formal-" + formal_real.SCOPE).exists()
    # Tampering with the independent case file breaks check.
    cases_path = Path(str(info["cases_file"]))
    original = cases_path.read_bytes()
    cases_path.write_bytes(original + b" ")
    with pytest.raises(ValueError):
        driver.check()
    cases_path.write_bytes(original)
    assert driver.check()["request_sha256"] == row["request_sha256"]
    # Execute without an injected gateway/runtime fails closed after approvals.
    from .test_formal_driver import _approvals

    user, s0 = _approvals(root, summary["scope"], summary["operator"],
                          summary["request_sha256"])
    with pytest.raises(PermissionError):
        driver.execute(driver.request_path, user, s0)
    assert not (root / ("formal-" + formal_real.SCOPE)).exists()


def test_formal_settlement_new_locations_fallback_from_markers(
        tmp_path: Path) -> None:
    world = _add_world(tmp_path / "fallback")
    runtime = _AddRuntime()
    spec_c = _side_spec(world, "C")
    spec_t = _side_spec(world, "T")
    c_init = runtime.initial_drc(spec_c)
    t_init = runtime.initial_drc(spec_t)
    c_final = runtime.final_drc(spec_c, c_init, world["design"].action)
    t_final = replace(
        runtime.final_drc(spec_t, t_init, world["design"].action),
        new_locations=())
    stages = ((c_init, c_final), (t_init, t_final))
    verdict = FormalVerdict(
        "REFUTED", g2=("ADVANCE", "REJECTED"),
        reports=(c_init.report_digest, t_init.report_digest,
                 c_final.report_digest, t_final.report_digest))
    out = tmp_path / "fallback-out"
    out.mkdir()
    settled = settle_formal(
        world["prefix"], world["claim"], world["design"], world["booking"],
        world["identity"], verdict, stages, world["learn"],
        out, world["freeze"], world["manifest"], policy=world["policy"])
    assert settled.published and settled.receipt is not None
    assert settled.replay is not None and settled.replay.ok


def test_package_material_binding_tamper_and_precheck(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    if not (formal_real.BENCH / "testcase/asap7/block/gds/Block5.gds").is_file():
        pytest.skip("official BENCH not present")
    with pytest.raises(ValueError, match="frozen G03 input digest"):
        formal_real.c_initial_gds(b"tampered-gds")
    monkeypatch.setattr(formal_real, "G03_INPUT_DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="official Block5 GDS differs"):
        formal_real.build_experiment_package(tmp_path.resolve() / "bad-digest")
    monkeypatch.undo()
    root = (tmp_path / "pkg").resolve()
    info = formal_real.build_experiment_package(root)
    precheck = Path(str(info["root"])) / "driver" / "real_stage_precheck.py"
    assert precheck.read_text() == formal_real.real_stage_precheck_script()
    missing = subprocess.run(
        [sys.executable, "-B", str(precheck), "--root", str(root)],
        capture_output=True, text=True, check=False)
    assert missing.returncode == 2
    reports = tmp_path / "reports"
    reports.mkdir()

    def report(path: Path, total: int, target_keys: tuple[str, ...]) -> None:
        rules: dict[str, object] = {}
        if target_keys:
            rules[formal_real.TARGET_RULE] = {
                "violation_count": len(target_keys),
                "violations": [{"key": key} for key in target_keys]}
        path.write_text(json.dumps({
            "total_violations": total, "rules": rules}, sort_keys=True))

    target_key = json.dumps({"bbox": [3076, 3204, 3076, 3276]},
                            sort_keys=True)
    report(reports / "T-initial.json", 68, ())
    report(reports / "T-final.json", 69, (target_key,))
    report(reports / "C-initial.json", 0, ())
    report(reports / "C-final.json", 0, ())
    passed = subprocess.run(
        [sys.executable, "-B", str(precheck), "--root", str(root),
         "--reports-dir", str(reports)],
        capture_output=True, text=True, check=False)
    assert passed.returncode == 0, passed.stderr
    report(reports / "T-initial.json", 67, ())
    failed = subprocess.run(
        [sys.executable, "-B", str(precheck), "--root", str(root),
         "--reports-dir", str(reports)],
        capture_output=True, text=True, check=False)
    assert failed.returncode == 1
    # Claim source input digest and booking material inputs are cross-checked.
    from rsi_eda.drs.formal_driver import Driver

    claims = Path(str(info["claim_registration"]))
    original_claims = claims.read_bytes()
    node = json.loads(original_claims)
    node["claims"][0]["source"]["input_digest"] = "a" * 64
    claims.write_text(json.dumps(node, sort_keys=True))
    with pytest.raises(ValueError, match="claim source input digest differs"):
        Driver(root).freeze()
    claims.write_bytes(original_claims)
    config_path = Path(str(info["config"]))
    original_config = config_path.read_bytes()
    config = json.loads(original_config)
    config["booking"]["inputs"] = [
        item for item in config["booking"]["inputs"]
        if item != _sha(Path(str(info["c_gds"])).read_bytes())]
    config_path.write_text(json.dumps(config, sort_keys=True, indent=2))
    with pytest.raises(ValueError, match="booking inputs missing gds C digest"):
        Driver(root).freeze()
    config_path.write_bytes(original_config)


def test_real_c_arm_invariant_report_adapter_g2_and_refuted(
        tmp_path: Path) -> None:
    from .test_formal_adapter import FakeParser, _materials

    root = (tmp_path / "real-c").resolve()
    root.mkdir(parents=True)
    claim_world = _add_world(tmp_path / "claim")
    design = claim_world["design"]
    outside_key = _marker_key(2720, 3204)
    inside_key = _marker_key(3076, 3204)
    raw = (
        "<?xml version=\"1.0\"?><report-database><top-cell>Block2</top-cell>"
        "<categories><category><name>'V2.M3.EN.2'</name></category></categories>"
        f"<items><item><category>'V2.M3.EN.2'</category><values>"
        f"<value>{outside_key}</value></values></item></items>"
        "</report-database>").encode()

    class InvariantParser(FakeParser):
        def build_drc_json(self, parsed: dict[str, Any], case_name: str,
                           design_type: str) -> dict[str, Any]:
            _ = parsed, case_name, design_type
            return {"rules": {"V2.M3.EN.2": {
                "violations": [{"key": outside_key}],
                "violation_count": 1}}, "total_violations": 1}

        def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
            return str(violation["key"])

    built = _materials(root, raw={"C": raw, "T": raw}, targets=())
    am = built.materials
    outside = ("V2.M3.EN.2", outside_key, 1)
    inside = ("V2.M3.EN.2", inside_key, 1)
    common: dict[str, Any] = dict(
        hard_items=_hard_items(), rule_bundle=formal_real.RULE_BUNDLE,
        unit="DBU", measure=(0, 4),
        deck_sha256=str(am.assets.entries["deck"].sha256),
        target_rule=formal_real.TARGET_RULE, window=formal_real.TARGET_WINDOW)
    reports = {
        ("C", "initial"): DrcReport(
            am.gds["C"].sha256 or "", am.reports["C"].sha256 or "",
            markers=(outside,), **common),
        ("T", "initial"): DrcReport(
            am.gds["T"].sha256 or "", am.reports["T"].sha256 or "",
            markers=(outside,), **common),
        ("C", "final"): DrcReport(
            _sha(b"c-final-gds"), am.reports["C"].sha256 or "",
            markers=(outside,), **common),
        ("T", "final"): DrcReport(
            _sha(b"t-final-gds"), _sha(b"t-final-report"),
            markers=(outside, inside), **common),
    }
    gateway = FakeGateway(expected=built.expected, reports=reports,
                          parser=InvariantParser())
    adapter = FormalAdapter(
        gateway,
        AdapterGrant(_adapter_manifest(), "rt-offline-approval", (root,)),
        am)

    def spec(side: Literal["C", "T"]) -> FormalSideSpec:
        return FormalSideSpec(
            side, formal_real.PAIR_ID, "0" * 64, "1" * 64, "clean", "clean",
            formal_real.ACTION, formal_real.RULE_BUNDLE, "DBU", (0, 4),
            design.derived, "Block5", (formal_real.G03_INPUT_DIGEST,), 7,
            formal_real.CLAIM_ID, design)

    spec_c, spec_t = spec("C"), spec("T")
    for item in (spec_c, spec_t):
        assert adapter.install_before(item)
        assert adapter.route(item)
        assert adapter.normalize(item)
        assert adapter.sanity(item) == "clean"
        assert adapter.install_after(item)
    initial_c = adapter.initial_drc(spec_c)
    initial_t = adapter.initial_drc(spec_t)
    assert initial_c.outcome == "clean" and initial_t.outcome == "clean"
    assert initial_c.initial_target_count == 0
    final_c = adapter.final_drc(spec_c, initial_c, formal_real.ACTION)
    final_t = adapter.final_drc(spec_t, initial_t, formal_real.ACTION)
    assert final_c.report_digest == initial_c.report_digest
    assert final_c.gds_sha256 != initial_c.gds_sha256
    assert final_c.outcome == "clean" and final_c.new_locations == ()
    assert final_c.new_via is False and final_c.target_new_count == 0
    assert final_t.outcome == "violation" and final_t.new_locations
    assert final_t.target_new_count == 1
    g2_c = adapter.g2(spec_c, initial_c, final_c)
    g2_t = adapter.g2(spec_t, initial_t, final_t)
    assert g2_c == "REJECTED" and g2_t == "REJECTED"
    verdict = judge_formal_pair(
        claim_world["claim"], design,
        {"C": initial_c, "T": initial_t}, {"C": final_c, "T": final_t},
        {"C": g2_c, "T": g2_t}, {"C": True, "T": True}, (), True)
    assert verdict.status == "REFUTED"
    assert verdict.g2 == ("REJECTED", "REJECTED")
    assert any("observed clean/violation" in reason
               for reason in verdict.reasons)


def test_real_c_arm_invariant_report_add_publish_and_p09(
        tmp_path: Path) -> None:
    # Downstream add/learn+p09/close/restore/replay use the fake runtime;
    # real FormalAdapter G2/REFUTED is covered by the preceding test.
    world = _add_world(tmp_path / "invariant", invariant_control=True)
    result = run_formal_drs(
        world["prefix"], world["registration"], world["design"],
        world["booking"], world["manifest"], world["policy"],
        world["runtime"], FormalLedger(10), world["output"],
        freeze=world["freeze"], learn=world["learn"], p09=world["plan"],
        published=("evt-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.pending == ""
    assert result.check is not None and result.check.passed
    assert result.check.rescore == "0.25"
    assert result.hits == ("g07-ind-positive-reserve4",)
    assert result.excluded == ("g07-ind-negative-reserve0",)
    row = json.loads(result.index.read_bytes())
    assert (row["stages"]["C"]["final"]["report_digest"]
            == row["stages"]["C"]["initial"]["report_digest"])
    assert row["stages"]["C"]["final"]["new_locations"] == []
    assert row["stages"]["T"]["final"]["new_locations"]
    assert row["verdict"]["status"] == "REFUTED"
    assert row["verdict"]["g2"] == ["REJECTED", "REJECTED"]
    assert row["learn"]["published"] is True
    assert row["learn"]["replay"]["ok"] is True
    assert row["p09"]["post_publish"] is True
    close_formal(world["output"], world["prefix"])
    restored = restore_formal(world["output"] / "anchor.json", world["prefix"])
    assert restored.p09_plan_digest == result.p09_plan_digest
    assert replay_formal(world["output"] / "anchor.json", world["prefix"]).ok
