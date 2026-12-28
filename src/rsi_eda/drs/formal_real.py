"""Offline package helpers for the g07-p99-a1 Block5 formal experiment.

These helpers only prepare static data, hashes and deterministic edits.  Nothing
here starts KLayout, docker, a container, a model, the network or a real
scorer.  The generated C initial script/GDS is a candidate frozen input; the
real stage must still re-render and run the official DRC/sanity before the
formal run is released (fail closed on any mismatch).
"""
from __future__ import annotations

import ast
import json
import struct
from collections.abc import Callable, Mapping
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from rsi_eda.block.materialize import BlockDraft
from rsi_eda.block.permissions import BlockAction, BlockPolicy, EditPermit
from rsi_eda.block.permissions import authorize_block
from rsi_eda.block.placement import EdgeRef
from rsi_eda.block.script import parse_script
from rsi_eda.core.geometry import Interval
from rsi_eda.drs.formal_model import FormalDesign
from rsi_eda.drs.formal_runtime import FormalSideSpec
from rsi_eda.drs.formal_source import load_formal_prefix
from rsi_eda.drs.formal_validation import FormalIndependentCase
from rsi_eda.memory.eligibility import LearningPermit, SealedSource
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import FactRegistry, FactSpec

BENCH = Path(
    "/Users/marcher/.zcode/workspace/"
    "1798102395054-a6142920-96bd-478e-9157-117e93aaacd3/"
    "EvoDRC/DAC26_DRC_Benchmark")
V8_PREFIX = Path(
    "/Users/marcher/Developer/RSI-EDA-workspace/evidence/"
    "RSI-EDA-w10-actor-r7-v8.d97MU4rW/results-g06-w10-rsi-v8/"
    "original/prefix.json")
V8_DIGEST = "207079c0d3c1b8a80fad4c3395c4a865deb2163646e622ae27919f7095e559cb"
V8_INDEX_SHA = "8ce8cba65101da1854a3c2ae7e96faa14144d24a2dff79e2dab1f9d5297b2977"
V8_COMMIT = "4964c20e87dae37b2e62125ecd69035c51332ad761e14a8f5fed66b81eae8a6b"
V8_SNAPSHOT = "e43274f49084b662e1be26a04c7271c59c9a64c3b8dc757b9146da4ddc64caf8"
G03_ROOT = Path(
    "/Users/marcher/Developer/RSI-EDA-workspace/evidence/"
    "RSI-EDA-g03-real-v5.1f57d8e5")
G03_CANDIDATE = (
    "candidate/r1.pf6a38d3aef86da7a7deeae9e8251f45ee4aaebd9757a822ffe1bd2449a332729")
G03_INPUT_DIGEST = (
    "f6a38d3aef86da7a7deeae9e8251f45ee4aaebd9757a822ffe1bd2449a332729")
DECK_SHA = "da33b045aa6565ebe6fbd1d55c2f20303e74fe39c5f7ffe8a1488367cba12e7d"
DECK_TASK = "asap7.lydrc"

SCOPE = "g07-p99-real-a1"
CLAIM_ID = "g07-p99-a1-v2m3en"
PAIR_ID = "g07-p99-a1"
SEAL_ID = "G07-A1-g03-v2m3en"
RULE_BUNDLE = "asap7-official:sha256:" + DECK_SHA
ACTION = "move_edge:p893:right:4"
METRIC = "new_target_marker_count"
VARIABLE = "v2_m3_edge_reserve_dbu"
TARGET_RULE = "V2.M3.EN.2"
TARGET_WINDOW = (3000, 3150, 3160, 3330)
AUTHORIZATION = "g07-p99-a1-v2m3en-add-user-s0-v1"
PROPOSITION = (
    "On Block5, moving the right edge of M3 polygon p893 by 4 DBU keeps the "
    "V2.M3.EN.2 target window free of new violations on both registered starts.")
P09_EVIDENCE = ""  # filled by the driver from the frozen independent-case file
C_FAMILY = "g07-independent-v2m3en"
C_SCRIPT_SOURCE = "d2084e201d5b2163708e60656361a4c9f2c80eafc697de087311a57fc7617f13"
ORIGINAL_GDS_SHA = G03_INPUT_DIGEST

_C_SCRIPT_TARGET = (
    "cell_Block5.insert(pya.CellInstArray("
    "cell_VIA_VIA23_1_3_36_36.cell_index(), pya.Trans(0, False, "
    "pya.Vector(2896, 3240))))")
_C_SCRIPT_REPLACEMENT = (
    "cell_Block5.insert(pya.CellInstArray("
    "cell_VIA_VIA23_1_3_36_36.cell_index(), pya.Trans(0, False, "
    "pya.Vector(2900, 3240))))")
_C_GDS_CELL = "VIA_VIA23_1_3_36_36"


def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def c_initial_script(source_text: str) -> str:
    """Generate the C arm script by one registered 4 DBU VIA-instance shift."""
    if source_text.count(_C_SCRIPT_TARGET) != 1:
        raise ValueError("expected exactly one Block5 VIA_VIA23 partner placement")
    if sha256_bytes(source_text.encode("utf-8")) != C_SCRIPT_SOURCE:
        raise ValueError("source script differs from official Block5.py")
    result = source_text.replace(_C_SCRIPT_TARGET, _C_SCRIPT_REPLACEMENT, 1)
    index = parse_script(result)
    if not index.supported or index.top_cell != "Block5":
        raise ValueError("C initial script is not a supported Block5 script")
    return result


def _gds_records(raw: bytes
                 ) -> list[tuple[int, int, int, int, bytes]]:
    records: list[tuple[int, int, int, int, bytes]] = []
    pos = 0
    while pos < len(raw):
        if len(raw) - pos < 4:
            raise ValueError("truncated GDS record header")
        length, record_type, data_type = struct.unpack(">HBB", raw[pos:pos + 4])
        if length < 4 or pos + length > len(raw):
            raise ValueError("invalid GDS record length")
        records.append((pos, length, record_type, data_type,
                        raw[pos + 4:pos + length]))
        pos += length
    return records


def c_initial_gds(original_gds: bytes) -> bytes:
    """Patch only the registered VIA_VIA23 SREF by +4 DBU (pure Python)."""
    if sha256_bytes(original_gds) != G03_INPUT_DIGEST:
        raise ValueError("source GDS differs from the frozen G03 input digest")
    records = _gds_records(original_gds)
    cell = ""
    sname: str | None = None
    target_data_pos: int | None = None
    for pos, length, record_type, data_type, data in records:
        if record_type == 0x06:
            cell = data.rstrip(b"\x00").decode("ascii", errors="strict")
        elif record_type == 0x12:
            sname = data.rstrip(b"\x00").decode("ascii", errors="strict")
        elif record_type == 0x10 and cell == "Block5" and sname == _C_GDS_CELL:
            if length != 12 or data_type != 0x03 or len(data) != 8:
                raise ValueError("unexpected Block5 VIA_VIA23 XY record")
            xy = struct.unpack(">ii", data)
            if xy == (2896, 3240):
                if target_data_pos is not None:
                    raise ValueError("duplicate Block5 VIA_VIA23 target placement")
                target_data_pos = pos + 4
        elif record_type == 0x11:
            sname = None
    if target_data_pos is None:
        raise ValueError("missing Block5 VIA_VIA23 target placement")
    patched = bytearray(original_gds)
    patched[target_data_pos:target_data_pos + 8] = struct.pack(">ii", 2900, 3240)
    if bytes(patched) == original_gds:
        raise ValueError("C GDS patch did not change bytes")
    if _gds_records(bytes(patched)) != [
            (pos, length, rt, dt,
             (struct.pack(">ii", 2900, 3240)
              if pos + 4 == target_data_pos else data))
            for pos, length, rt, dt, data in records]:
        raise ValueError("C GDS patch broke record layout")
    return bytes(patched)


def static_geometry(script_text: str) -> dict[str, Any]:
    """Static top/via coordinates used to document the C arm rationale."""
    from rsi_eda.block.placement import project_shapes

    index = parse_script(script_text)
    if not index.supported or index.top_cell != "Block5":
        raise ValueError("unsupported Block5 script")
    projections = project_shapes(index)
    top = index.cells["Block5"]
    shapes = {}
    for name in ("p893", "p925", "p980", "p878"):
        poly = next((item for item in top.polygons if item.name == name), None)
        if poly is not None:
            xs = [x for x, _ in poly.points]
            ys = [y for _, y in poly.points]
            shapes[name] = (poly.layer, min(xs), min(ys), max(xs), max(ys))
    v2 = [
        (item.polygon, item.layer,
         min(x for x, _ in item.vertices), min(y for _, y in item.vertices),
         max(x for x, _ in item.vertices), max(y for _, y in item.vertices))
        for item in projections
        if item.layer == 25 and item.cell == "VIA_VIA23_1_3_36_36"
        and 2500 <= min(x for x, _ in item.vertices) <= 3200
        and 3000 <= min(y for _, y in item.vertices) <= 3400]
    m3 = [
        (item.instance, item.polygon, item.layer,
         min(x for x, _ in item.vertices), min(y for _, y in item.vertices),
         max(x for x, _ in item.vertices), max(y for _, y in item.vertices))
        for item in projections
        if item.layer == 30 and item.cell == "VIA_VIA23_1_3_36_36"
        and 2500 <= min(x for x, _ in item.vertices) <= 3200
        and 3000 <= min(y for _, y in item.vertices) <= 3400]
    return {"shapes": shapes, "v2": v2, "m3": m3}


def target_reserve(script_text: str) -> int:
    """Static V2-right minus p893-right reserve in DBU."""
    geometry = static_geometry(script_text)
    shapes: dict[str, Any] = geometry["shapes"]
    p893 = shapes.get("p893")
    v2 = geometry["v2"]
    if not isinstance(p893, tuple) or not isinstance(v2, list):
        raise ValueError("missing static target geometry")
    p893_right = int(p893[3])
    rights = [int(item[4]) for item in v2 if isinstance(item, tuple)]
    if not rights:
        raise ValueError("missing target V2 instance")
    return max(rights) - p893_right


def design() -> FormalDesign:
    return FormalDesign(
        pair_id=PAIR_ID, metric=METRIC,
        metrics=(METRIC, "target_marker_count", "hard"),
        variable=VARIABLE,
        fixed=("block", "p893", "layer_stack", "rule_deck", "edit_window",
               "target_window", "seed", "repeat", "side_start"),
        actions=(ACTION,), rule_bundle=RULE_BUNDLE,
        initial=("clean", "clean"),
        derived=("new_target_marker_count", "target_marker_count"),
        action_map=(("C", ACTION), ("T", ACTION)),
        criteria=("target-window V2.M3.EN.2 markers determine initial/final "
                  "outcomes; full markers still determine G2"),
        measure=(0, 4), scope=Interval(0, 4), unit="DBU", tolerance=0,
        expected=("clean", "clean"), budget_drc=4,
        target_rule=TARGET_RULE, window=TARGET_WINDOW,
        physical_relation="enclosure", topology="via", exclusive_lower=True)


def memory_registry(design_obj: FormalDesign | None = None) -> FactRegistry:
    design_obj = design_obj if design_obj is not None else design()
    return FactRegistry(
        facts={
            design_obj.variable: FactSpec(
                design_obj.variable, "int", design_obj.unit,
                ("gte", "gt", "lte"), "measure", "target"),
        },
        rule_bundles=frozenset({design_obj.rule_bundle}))


def claim_permits() -> tuple[LearningPermit, ...]:
    return (
        LearningPermit(SEAL_ID, ("selection", "learn", "dispute"), True),
    )


def claim_registration_doc(prefix_binding: Mapping[str, str],
                           evidence: tuple[tuple[str, str], ...]
                           ) -> dict[str, object]:
    """Build one schema-valid add-path claim registration JSON document."""
    return {
        "version": 1,
        "claims": [{
            "claim_id": CLAIM_ID,
            "origin": "repair",
            "prefix": dict(prefix_binding),
            "source": {
                "seal_id": SEAL_ID,
                "task_id": "g03-real-v5/Block5/r1",
                "input_digest": G03_INPUT_DIGEST,
                "split": "development",
                "sealed": True,
            },
            "proposition": PROPOSITION,
            "metric": METRIC,
            "rule_bundle": RULE_BUNDLE,
            "layer": 30,
            "roles": ["M3", "V2"],
            "scope": {"lo": 0, "hi": 4},
            "action": ACTION,
            "expected": ["clean", "clean"],
            "opening_revision": None,
            "evidence": [{"path": path, "sha256": digest}
                         for path, digest in evidence],
            "permits": [{
                "seal_id": SEAL_ID,
                "purposes": ["selection", "learn", "dispute"],
                "async_transfer": True,
            }],
            "authorization": AUTHORIZATION,
            "experience_id": None,
        }],
    }


def independent_cases_doc() -> list[dict[str, object]]:
    """Frozen independent-question definitions (positive reserve=4, excluded 0)."""
    rows: list[dict[str, object]] = []
    for name, retain, reserve, family in (
        ("g07-ind-positive-reserve4", True, 4, C_FAMILY + "-positive"),
        ("g07-ind-negative-reserve0", False, 0, C_FAMILY + "-negative"),
    ):
        parent = canonical_digest(("g07-ind-parent", name))
        report = canonical_digest(("g07-ind-report", name))
        rows.append({
            "name": name, "retain": retain, "family": family,
            "target": {
                "parent_digest": parent, "report_digest": report,
                "revision": 1, "marker_role": "target",
                "interval": [0, 4], "rule_id": TARGET_RULE,
            },
            "facts": {
                "revision": 1, "parent_digest": parent, "report_digest": report,
                "rule_bundle": RULE_BUNDLE, "rule_id": TARGET_RULE,
                "dbu": 4000, "registered_dbu": {RULE_BUNDLE: 4000},
                "compatible_bundles": [],
                "source_permitted": True, "physical_relation": "enclosure",
                "topology": "via", "target_net": "block5-net",
                "contributors": [], "protected": False,
                "remote_protected": False, "placements_modifiable": True,
                "values": {VARIABLE: reserve, "p893_right_edge_dbu": 3076},
                "context": "Block5 target window",
            },
            "source": {
                "seal_id": f"seal-{name}", "origin": "acceptance",
                "split": "acceptance", "sealed": True, "reserved": True,
            },
            "required_observations": [VARIABLE, "p893_right_edge_dbu"],
            "observations": [VARIABLE, "p893_right_edge_dbu"],
            "aliases": [], "near_duplicates": [],
            "material_id": canonical_digest(("g07-ind-material", name)),
            "artifact_digest": canonical_digest(("g07-ind-artifact", name)),
        })
    return rows


def independent_cases_from_doc(rows: list[dict[str, object]],
                               registration: str, evidence_digest: str
                               ) -> tuple[FormalIndependentCase, ...]:
    cases: list[FormalIndependentCase] = []
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("independent case document needs two cases")
    def as_dict(value: object, label: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"invalid independent {label}")
        return cast(dict[str, Any], value)

    def as_list(value: object, label: str) -> list[object]:
        if not isinstance(value, list):
            raise ValueError(f"invalid independent {label}")
        return cast(list[object], value)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid independent case row")
        target_doc = as_dict(row.get("target"), "target")
        facts_doc = as_dict(row.get("facts"), "facts")
        source_doc = as_dict(row.get("source"), "source")
        interval_raw = as_list(target_doc["interval"], "target interval")
        registered_raw = as_dict(facts_doc["registered_dbu"], "registered dbu")
        values_raw = as_dict(facts_doc["values"], "facts values")
        target = Target(
            str(target_doc["parent_digest"]), str(target_doc["report_digest"]),
            int(target_doc["revision"]), str(target_doc["marker_role"]),
            (int(str(interval_raw[0])), int(str(interval_raw[1]))),
            str(target_doc["rule_id"]))
        facts = LocalFacts(
            revision=int(facts_doc["revision"]),
            parent_digest=str(facts_doc["parent_digest"]),
            report_digest=str(facts_doc["report_digest"]),
            rule_bundle=str(facts_doc["rule_bundle"]),
            rule_id=str(facts_doc["rule_id"]),
            dbu=int(facts_doc["dbu"]),
            registered_dbu={str(k): int(v) for k, v in registered_raw.items()},
            compatible_bundles=frozenset(str(x) for x in as_list(
                facts_doc["compatible_bundles"], "compatible bundles")),
            source_permitted=bool(facts_doc["source_permitted"]),
            physical_relation=str(facts_doc["physical_relation"]),
            topology=str(facts_doc["topology"]),
            target_net=str(facts_doc["target_net"]),
            contributors=(),
            protected=bool(facts_doc["protected"]),
            remote_protected=bool(facts_doc["remote_protected"]),
            placements_modifiable=bool(facts_doc["placements_modifiable"]),
            values={str(k): int(v) for k, v in values_raw.items()},
            context=str(facts_doc["context"]))
        source = SealedSource(
            str(source_doc["seal_id"]), str(source_doc["origin"]),
            str(source_doc["split"]), bool(source_doc["sealed"]),
            reserved=bool(source_doc.get("reserved", True)))
        cases.append(FormalIndependentCase(
            name=str(row["name"]), retain=bool(row["retain"]),
            family=str(row["family"]), target=target, facts=facts,
            source=source, registration=registration,
            evidence_digest=evidence_digest,
            required_observations=tuple(str(x) for x in as_list(
                row["required_observations"], "required observations")),
            observations=tuple(str(x) for x in as_list(
                row["observations"], "observations")),
            aliases=tuple(str(x) for x in as_list(row["aliases"], "aliases")),
            near_duplicates=tuple(str(x) for x in as_list(
                row["near_duplicates"], "near duplicates")),
            material_id=str(row["material_id"]),
            artifact_digest=str(row["artifact_digest"])))
    return tuple(cases)


def independent_cases(registration: str, evidence_digest: str
                      ) -> tuple[FormalIndependentCase, ...]:
    return independent_cases_from_doc(independent_cases_doc(), registration,
                                      evidence_digest)


def seal_g03_evidence(source_root: Path, destination: Path,
                      relative_files: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Copy frozen G03 evidence into one new read-only seal directory."""
    destination.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, str] = {}
    evidence: list[tuple[str, str]] = []
    for relative in relative_files:
        source = source_root / relative
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"missing G03 evidence file: {relative}")
        raw = source.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        target.chmod(0o444)
        digest = sha256_bytes(raw)
        manifest[relative] = digest
        evidence.append((str(target.resolve()), digest))
    manifest_path = destination / "seal-manifest.json"
    with manifest_path.open("xb") as stream:
        stream.write(json.dumps({"seal_id": SEAL_ID, "files": manifest},
                                sort_keys=True, indent=2).encode() + b"\n")
    manifest_path.chmod(0o444)
    return tuple(evidence)


def action_plan_factory(script_paths: Mapping[str, Path], sanity_path: Path
                        ) -> Callable[[FormalSideSpec, str],
                                      tuple[tuple[EditPermit, ...], BlockDraft]]:
    """Build the frozen R99 move_edge p893 right 4 candidate plan."""
    sanity_source = sanity_path.read_text()
    parsed = _sanity_policy(sanity_source)
    policy = BlockPolicy(parsed[0], parsed[1])

    def plan(request: FormalSideSpec, action: str
             ) -> tuple[tuple[EditPermit, ...], BlockDraft]:
        if action != ACTION:
            raise ValueError("unregistered formal action")
        path = script_paths.get(request.side)
        if path is None:
            raise ValueError("missing side script")
        from rsi_eda.block.placement import map_placements, project_shapes
        from rsi_eda.block.placement import TopGeometry, TopShape

        source = path.read_text()
        index = parse_script(source)
        if not index.supported or index.top_cell != "Block5" or index.dbu is None:
            raise ValueError("unsupported side script")
        projections = project_shapes(index)
        geometry = TopGeometry(
            index.top_cell, index.dbu, None,
            tuple(TopShape(item.layer, item.datatype, item.vertices)
                  for item in projections))
        placements = map_placements(index, geometry)
        poly = next((item for item in index.cells["Block5"].polygons
                     if item.name == "p893" and item.layer == 30), None)
        if poly is None:
            raise ValueError("missing p893 M3 polygon")
        xs = [x for x, _ in poly.points]
        ys = [y for _, y in poly.points]
        edge = EdgeRef(30, 0, "x", max(xs), min(ys), max(ys))
        block_action = BlockAction("move_edge", edge=edge, delta=4)
        permit = authorize_block(block_action, placements, policy, sanity_source)
        if not permit.allowed:
            raise ValueError("action not authorized: " + permit.reason)
        draft = BlockDraft(parent_digest=request.start_digest,
                           revision="formal-action",
                           actions=(block_action,))
        return (permit,), draft

    return plan


def _sanity_policy(source: str) -> tuple[frozenset[tuple[int, int]], str]:
    values: dict[str, object] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                        "BLOCK_LOCKED_LAYERS", "VIA_CELL_PREFIX"):
                    values[target.id] = ast.literal_eval(node.value)
    layers = values.get("BLOCK_LOCKED_LAYERS")
    prefix = values.get("VIA_CELL_PREFIX")
    if not isinstance(layers, (set, frozenset, list, tuple)) or not isinstance(
            prefix, str):
        raise ValueError("missing official block permission policy")
    locked = frozenset((int(item[0]), int(item[1])) for item in layers)
    return locked, prefix


def report_json(design_obj: FormalDesign) -> dict[str, Any]:
    return asdict(design_obj)


G03_SEAL_FILES = (
    "result.json",
    "repair-run/repair-record.json",
    "repair-run/final.gds",
    "opening/drc/report.lyrpt",
    "opening/official.json",
    "opening/catalog.json",
    G03_CANDIDATE + "/layout.py",
    G03_CANDIDATE + "/layout.gds",
    G03_CANDIDATE + "/drc/report.lyrpt",
    G03_CANDIDATE + "/drc/drc.log",
    G03_CANDIDATE + "/sanity/sanity.json",
    G03_CANDIDATE + "/sanity/sanity.log",
    "m10.json",
    "docker.jsonl",
    "drc-runs.json",
    "install-before.json",
    "install-after.json",
    "request.json",
)


def _installation_doc() -> dict[str, Any]:
    request = json.loads((G03_ROOT / "request.json").read_text())
    expected = request["expected"]
    return {
        "image_tag": str(expected["image_tag"]),
        "image_digest": str(expected["image_digest"]),
        "klayout_version": str(expected["klayout_version"]),
        "python_version": str(expected["python_version"]),
        "dependencies": [[str(name), str(version)]
                         for name, version in expected["dependencies"]],
        "benchmark_arg": str(expected["benchmark_arg"]),
        "mounted_root": str(expected["mounted_root"]),
        "fixed_deck_sha256": str(expected["fixed_deck_sha256"]),
        "read_only": bool(expected["read_only"]),
        "network_disabled": bool(expected["network_disabled"]),
    }


def build_experiment_package(root: Path) -> dict[str, object]:
    """Create one offline evidence-root package (no driver freeze, no run)."""
    root = root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("experiment package root must be empty or missing")
    root.mkdir(parents=True, exist_ok=True)
    driver_dir = root / "driver"
    driver_dir.mkdir()
    materials = root / "materials"
    (materials / "scripts").mkdir(parents=True)
    (materials / "gds").mkdir(parents=True)
    work = root / "work"
    work.mkdir()
    seal_dir = root / "seal" / SEAL_ID
    seal_dir.parent.mkdir(parents=True)
    evidence = seal_g03_evidence(G03_ROOT, seal_dir, G03_SEAL_FILES)
    official_script = BENCH / "testcase/asap7/block/layout_script/Block5.py"
    official_gds = BENCH / "testcase/asap7/block/gds/Block5.gds"
    official_gds_bytes = official_gds.read_bytes()
    if sha256_bytes(official_gds_bytes) != G03_INPUT_DIGEST:
        raise ValueError("official Block5 GDS differs from G03 input digest")
    if sha256_file(G03_ROOT / "repair-run" / "final.gds") != G03_INPUT_DIGEST:
        raise ValueError("G03 repaired final GDS differs from input digest")
    source_text = official_script.read_text()
    c_text = c_initial_script(source_text)
    c_gds = c_initial_gds(official_gds_bytes)
    c_script_path = materials / "scripts" / "C.py"
    t_script_path = materials / "scripts" / "T.py"
    c_gds_path = materials / "gds" / "C.gds"
    t_gds_path = materials / "gds" / "T.gds"
    c_script_path.write_text(c_text)
    t_script_path.write_text(source_text)
    c_gds_path.write_bytes(c_gds)
    t_gds_path.write_bytes(official_gds_bytes)
    prefix = load_formal_prefix(V8_PREFIX, V8_DIGEST, V8_INDEX_SHA)
    binding = asdict(prefix.binding())
    claim_doc = claim_registration_doc(binding, evidence)
    claim_source = claim_doc["claims"][0]["source"]  # type: ignore[index]
    assert isinstance(claim_source, dict)
    if claim_source["input_digest"] != sha256_file(t_gds_path):
        raise ValueError("claim source input digest differs from T GDS")
    (driver_dir / "claims.json").write_text(
        json.dumps(claim_doc, sort_keys=True, indent=2) + "\n")
    cases_path = driver_dir / "p09-cases.json"
    cases_path.write_text(json.dumps(independent_cases_doc(), sort_keys=True,
                                     indent=2) + "\n")
    from rsi_eda.block.assets import inventory

    assets = inventory(BENCH, "Block5")
    if assets.missing:
        raise ValueError("official Block5 assets incomplete")
    entries = {name: {"path": str(asset.path), "sha256": str(asset.sha256)}
               for name, asset in assets.entries.items()}
    expected_install = _installation_doc()
    design_obj = design()
    adapter = {
        "assets": {"root": str(assets.root), "case": assets.case,
                   "entries": entries, "missing": []},
        "expected_install": expected_install,
        "scripts": {"C": str(c_script_path.resolve()),
                    "T": str(t_script_path.resolve())},
        "gds": {"C": str(c_gds_path.resolve()),
                "T": str(t_gds_path.resolve())},
        "reports": {"C": str((work / "initial-C.lyrpt").resolve()),
                    "T": str((work / "initial-T.lyrpt").resolve())},
        "case": "Block5", "workdir": str(work.resolve()), "targets": [],
        "dynamic_reports": True,
    }
    config = {
        "scope": SCOPE,
        "operator": "S0-acceptance-executor/" + SCOPE,
        "prefix": {"path": str(V8_PREFIX), "digest": V8_DIGEST,
                   "index_sha": V8_INDEX_SHA},
        "claim_registration": "claims.json",
        "authorization": AUTHORIZATION,
        "tools": [
            "install_before", "install_after", "route", "normalize",
            "sanity", "initial_drc", "final_drc", "g2",
        ],
        "permits": [{
            "seal_id": SEAL_ID,
            "purposes": ["selection", "learn", "dispute"],
            "async_transfer": True,
        }],
        "policy": {"required_drc": 4, "max_repeats": 1, "allow_add": True,
                   "learn_refuted": True, "retries": 0, "rebuilds": 0},
        "budget": {"drc": 4, "api": 0, "program": 0, "preview": 0,
                   "measure": 0, "sanity": 4, "calibration_drc": 1,
                   "containers": 16, "model_calls": 0, "learn_g3": 2,
                   "time_seconds": 3600},
        "time_limits": {"prepare_seconds": 120, "service_seconds": 900,
                        "claim_to_terminal_seconds": 1200},
        "design": asdict(design_obj),
        "booking": {"pair_id": PAIR_ID, "claim_id": CLAIM_ID,
                    "block": "Block5",
                    "inputs": [sha256_file(t_gds_path), sha256_file(c_gds_path),
                               sha256_file(t_script_path),
                               sha256_file(c_script_path)],
                    "required_drc": 4, "repeat": 1, "seed": 7},
        "output": "formal-" + SCOPE,
        "allowed_roots": [str(root), str(BENCH.resolve())],
        "adapter": adapter,
        "p09": {
            "cases_file": "p09-cases.json",
            "touched_families": ["g07-touched-family"],
            "touched_identities": ["g07-touched-identity"],
            "published": [],
        },
    }
    (driver_dir / "config.json").write_text(
        json.dumps(config, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    (driver_dir / "real_stage_precheck.py").write_text(
        real_stage_precheck_script())
    return {
        "root": str(root), "claim_registration": str(driver_dir / "claims.json"),
        "cases_file": str(cases_path),
        "config": str(driver_dir / "config.json"),
        "c_script": str(c_script_path), "c_gds": str(c_gds_path),
    }


PRECHECK_SCRIPT = r'''#!/usr/bin/env python3
"""Fail-closed real-stage precheck for g07-p99-a1 (not run offline).

The offline package only proves static digests and static geometry:
  T: p893 right 3076, target V2 right 3076 -> reserve 0; action +4 DBU -> 4.
  C: the single VIA_VIA23 partner is placed +4 DBU right (dx 2900):
     target V2 right 3080, p893 right 3076 -> reserve 4; p893 is unchanged.
Before any formal output is released, the approved real stage must render
both scripts in the frozen KLayout image, run official DRC/sanity and prove:
  T initial: full-image 68 markers, V2.M3.EN.2 target-window count 0;
  T final  : target window newly contains V2.M3.EN.2 (new_locations > 0);
  C initial/final: target window V2.M3.EN.2 count 0 and no new location.
This script exits 2 (fail closed) until --reports-dir supplies normalized
official JSON reports for those four runs; it never starts a tool itself.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

TARGET = "V2.M3.EN.2"
WINDOW = (3000, 3150, 3160, 3330)

def marker_key_bbox(key: str):
    try:
        data = json.loads(key)
    except Exception:
        return None
    bbox = data.get("bbox") if isinstance(data, dict) else None
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(type(v) is not int for v in bbox)):
        return None
    return tuple(bbox)

def inside(key: str) -> bool:
    bbox = marker_key_bbox(key)
    if bbox is None:
        return False
    return not (bbox[2] < WINDOW[0] or bbox[0] > WINDOW[2]
                or bbox[3] < WINDOW[1] or bbox[1] > WINDOW[3])

def target_count(report: dict) -> int:
    rules = report.get("rules", {})
    info = rules.get(TARGET, {}) if isinstance(rules, dict) else {}
    violations = info.get("violations", []) if isinstance(info, dict) else []
    total = 0
    for item in violations if isinstance(violations, list) else []:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        if key is None:
            key = json.dumps({"bbox": item.get("bbox")}, sort_keys=True)
        if isinstance(key, str) and inside(key):
            total += int(item.get("multiplicity", 1))
    return total

def total_count(report: dict) -> int:
    if type(report.get("total_violations")) is int:
        return int(report["total_violations"])
    rules = report.get("rules", {})
    return sum(int(v.get("violation_count", 0))
               for v in rules.values() if isinstance(v, dict))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--reports-dir", type=Path, default=None)
    args = ap.parse_args()
    config = json.loads((args.root / "driver" / "config.json").read_text())
    if config["budget"]["drc"] != 4 or not config["policy"]["allow_add"]:
        print("invalid frozen config", file=sys.stderr)
        return 1
    if (args.root / str(config["output"])).exists():
        print("formal output already exists", file=sys.stderr)
        return 1
    if args.reports_dir is None:
        print("real normalized reports are absent; fail closed", file=sys.stderr)
        return 2
    names = {"T_initial": "T-initial.json", "T_final": "T-final.json",
             "C_initial": "C-initial.json", "C_final": "C-final.json"}
    reports = {}
    for label, name in names.items():
        path = args.reports_dir / name
        if not path.is_file():
            print(f"missing real report {name}; fail closed", file=sys.stderr)
            return 2
        reports[label] = json.loads(path.read_bytes())
    checks = [
        (total_count(reports["T_initial"]) == 68, "T initial full count 68"),
        (target_count(reports["T_initial"]) == 0, "T initial target 0"),
        (target_count(reports["T_final"]) >= 1, "T final target new marker"),
        (target_count(reports["C_initial"]) == 0, "C initial target 0"),
        (target_count(reports["C_final"]) == 0, "C final target 0"),
    ]
    for ok, label in checks:
        if not ok:
            print("precheck failed: " + label, file=sys.stderr)
            return 1
    print("real precheck passed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
'''


def real_stage_precheck_script() -> str:
    """Return the same fail-closed real-stage precheck written to DEV5."""
    return PRECHECK_SCRIPT
