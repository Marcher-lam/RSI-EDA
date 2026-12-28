"""E13 formal contacts readers: pinned formal W prefix and formal DRS index."""
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rsi_eda import SYSTEM_NAME
from rsi_eda.block.placement import EdgeRef
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.evaluation import formal_contacts as fc
from rsi_eda.evaluation.branches import BranchViews
from rsi_eda.evaluation.e2 import _Contacts, _check_formal_contacts
from rsi_eda.evaluation.manifest import checked_path
from rsi_eda.runtime.budget import Ledger
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.mechanism import DevelopmentRule, flat_gds
from rsi_eda.wide.mechanism_backend import box
from rsi_eda.wide.partition import Material, Registry, place_family
from rsi_eda.wide.run import inventory_of
from rsi_eda.wide.signature import Feature, Goal, Scene, scene_signature
from rsi_eda.wide.transfer import describe, hierarchy_bytes, shift_edge, sample_transfer

from wide.test_transfer import fixture as transfer_binding


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _digest(data)


def _json(value: object) -> Any:
    return json.loads(json.dumps(value, default=str))


def _mechanism_scene(rule: DevelopmentRule, x: int) -> Scene:
    left = Feature("left", "S1", "a", 20, 0, ((0, 0), (12, 0), (12, 16), (0, 16)))
    right = Feature("right", "S2", "b", 20, 0,
                    ((x, 0), (x + 12, 0), (x + 12, 16), (x, 16)), actions=("translate_x",))
    goal = Goal(rule.name, ("left", "right"), Rect(0, 0, 30, 16), Interval(0, 16),
                layer=20, datatype=0)
    return Scene(rule.digest, 1000, (left, right), (goal,), edit_step=1, max_actions=4)


def _mechanism_candidate(scene: Scene, role: str, kind: str, delta: int) -> Scene:
    target = next(f for f in scene.features if f.role == role)
    b = box(target)
    if kind == "translate_x":
        new = Rect(b.x0 + delta, b.y0, b.x1 + delta, b.y1)
    elif kind == "move_left":
        new = Rect(b.x0 + delta, b.y0, b.x1, b.y1)
    else:
        new = Rect(b.x0, b.y0, b.x1 + delta, b.y1)
    points = ((new.x0, new.y0), (new.x1, new.y0), (new.x1, new.y1), (new.x0, new.y1))
    return Scene(scene.rule_bundle, scene.dbu_pm, tuple(
        Feature(f.role, f.source, f.net, f.layer, f.datatype, points, f.path, f.actions,
                f.protected) if f.role == role else f for f in scene.features),
        scene.goals, scene.bounds, scene.edit_step, scene.max_delta, scene.max_actions)


def _formal_world(tmp_path: Path) -> dict[str, Any]:
    """A two-task formal Wide run: rejected then admitted mechanism, admitted transfer."""
    root = (tmp_path / "run").resolve()
    root.mkdir(parents=True)
    rule = DevelopmentRule("LOCAL.S.1", 20, 0, 8)
    grid = GridPolicy(rule_bundle=rule.digest, x_period=1, y_period=1)
    version = "v1"
    source = Provenance("original", "device", sha256(b"device-material").hexdigest(),
                        "development", "dev")
    registry = Registry(grid, version, 1, (source,))
    pick1 = {"seed": {"task_id": "w-000001", "purpose": "mechanism", "revision": 0,
                      "seed": 1}, "cell": {"rule": "LOCAL.S.1"}, "reason": "base"}
    pick2 = {"seed": {"task_id": "w-000002", "purpose": "transfer", "revision": 0,
                      "seed": 2}, "cell": {"rule": "LOCAL.S.1"}, "reason": "base"}
    plan = {"policy": {"batch_id": "batch"}, "selected": [pick1, pick2]}

    # Task 1: revision 0 rejected, revision 1 admitted and edited.
    scene0 = _mechanism_scene(rule, 17)
    scene1 = _mechanism_scene(rule, 21)
    placed0 = place_family(
        Material(source, scene0, sha256(b"mechanism-0").hexdigest(), 0),
        "development", "new", registry)
    placed1 = place_family(
        Material(source, scene1, sha256(b"mechanism-1").hexdigest(), 0),
        "development", "new", registry)
    assert placed0.allowed and placed1.allowed
    first = root / "first"
    layout0 = flat_gds("MAIN", scene0)
    layout1 = flat_gds("MAIN", scene1)
    assert layout0 != layout1
    report0, report1 = _write(first / "v0/attempt-0/initial/report.json", b"r0"), \
        _write(first / "v1/attempt-0/initial/report.json", b"r1")
    gds0 = _write(first / "v0/attempt-0/initial/layout.gds", layout0)
    gds1 = _write(first / "v1/attempt-0/initial/layout.gds", layout1)
    for rev, scene, placed in ((0, scene0, placed0), (1, scene1, placed1)):
        doc = {"initial": _json(asdict(scene)), "placement": _json(asdict(placed))}
        _write(first / f"v{rev}/sample.json", json.dumps(doc, sort_keys=True).encode())
    charges = [{"input_digest": sha256(b"mechanism-charge").hexdigest()}]
    steps: list[dict[str, Any]] = [
        {"revision": 0, "attempt_id": 0, "input_digest": placed0.sample.input_digest,
         "signature": placed0.key.digest, "charges": charges,
         "result": {"status": "REJECTED", "gds_sha256": gds0, "report_sha256": report0}},
        {"revision": 1, "attempt_id": 0, "input_digest": placed1.sample.input_digest,
         "signature": placed1.key.digest, "charges": charges,
         "result": {"status": "ADMITTED", "gds_sha256": gds1, "report_sha256": report1}},
    ]
    action = {"role": "right", "kind": "translate_x", "delta": 3, "number": 1, "parent": gds1}
    candidate1 = _mechanism_candidate(scene1, "right", "translate_x", 3)
    cand1_bytes = flat_gds("MAIN", candidate1)
    cand1_path = first / "worker" / f"candidate-1-{gds1}" / "layout.gds"
    cand1_digest = _write(cand1_path, cand1_bytes)
    admission1 = (first / "admission-v1-t0.json")
    admission1_doc = {"plan": plan,
                      "slot": {"pick": pick1,
                               "binding": {"moving": "right", "material": {"top": "MAIN"}}},
                      "steps": steps,
                      "ready": {"sample": {"placement": _json(asdict(placed1))}}}
    admission1_digest = _write(admission1, json.dumps(admission1_doc, sort_keys=True).encode())
    archive1 = first / "worker/archive.json"
    row1 = {"task_id": "w-000001", "status": "SIMULATED_PASS", "spent": {"drc": 3},
            "steps": steps, "action": action,
            "candidate": {"gds": str(cand1_path), "gds_sha256": cand1_digest},
            "artifacts": {str(admission1): admission1_digest, str(cand1_path): cand1_digest}}
    archive1_digest = _write(archive1, json.dumps(row1, sort_keys=True).encode())
    task1 = {"task_id": "w-000001", "family": placed1.family_id, "completed": True,
             "spent": {"drc": 3},
             "archive": {"path": str(archive1), "digest": archive1_digest,
                         "status": "SIMULATED_PASS"},
             "steps": [{"revision": s["revision"], "attempt_id": 0,
                        "signature": s["signature"], "status": s["result"]["status"],
                        "charges": s["charges"]} for s in steps]}

    # Task 2: one admitted transfer task, real hierarchy and physical edit.
    out2 = root / "second" / "v0"
    binding = transfer_binding(out2)
    ledger = Ledger("transfer", {"drc": 1}, seconds=30)
    resolved = sample_transfer(binding.template, binding.seeds.rows[0], binding, ledger)
    second = root / "second"
    initial_scene = resolved.initial
    _write(second / "v0/attempt-0/initial/layout.gds", resolved.gds.read_bytes())
    report2 = _write(second / "v0/attempt-0/initial/report.json", b"r2")
    placed2 = resolved.placement
    steps2 = [{"revision": 0, "attempt_id": 0,
               "input_digest": placed2.sample.input_digest,
               "signature": placed2.key.digest, "charges": [],
               "result": {"status": "ADMITTED", "gds_sha256": resolved.gds_sha256,
                          "report_sha256": report2}}]
    target = next(f for f in initial_scene.features if f.role == "i0001_pad")
    rect = box(target)
    edge = EdgeRef(target.layer, target.datatype, "x", rect.x0, rect.y0, rect.y1)
    cand_material, affected = shift_edge(resolved.material, edge, 4, binding)
    assert "i0001_pad" in affected
    cand2_scene = describe(cand_material, binding)
    cand2_bytes = hierarchy_bytes(cand_material)
    cand2_path = second / "worker" / f"candidate-1-{resolved.gds_sha256}" / "layout.gds"
    cand2_digest = _write(cand2_path, cand2_bytes)
    action2 = {"role": "i0001_pad", "kind": "move_left", "delta": 4, "number": 1,
               "parent": resolved.gds_sha256}
    admission2 = second / "admission-v0-t0.json"
    admission2_doc = {"plan": plan,
                      "slot": {"pick": pick2, "binding": _json(asdict(binding))},
                      "steps": steps2,
                      "ready": {"sample": {"placement": _json(asdict(placed2))}}}
    admission2_digest = _write(admission2, json.dumps(admission2_doc, sort_keys=True).encode())
    archive2 = second / "worker/archive.json"
    row2 = {"task_id": "w-000002", "status": "SIMULATED_PASS", "spent": {"drc": 3},
            "steps": steps2, "action": action2,
            "candidate": {"gds": str(cand2_path), "gds_sha256": cand2_digest},
            "artifacts": {str(admission2): admission2_digest, str(cand2_path): cand2_digest}}
    archive2_digest = _write(archive2, json.dumps(row2, sort_keys=True).encode())
    task2 = {"task_id": "w-000002", "family": placed2.family_id, "completed": True,
             "spent": {"drc": 3},
             "archive": {"path": str(archive2), "digest": archive2_digest,
                         "status": "SIMULATED_PASS"},
             "steps": [{"revision": 0, "attempt_id": 0,
                        "signature": steps2[0]["signature"], "status": "ADMITTED",
                        "charges": []}]}

    batch = {
        "plan": plan,
        "samples": [dict(_json(asdict(placed1)), task_id="w-000001"),
                    dict(_json(asdict(placed2)), task_id="w-000002")],
        "tasks": [task1, task2],
    }
    inventory = inventory_of(root)
    state = {"version": 1, "batches": [batch],
             "evidence": {str(root / rel): digest for rel, digest in inventory.items()}}
    return {"root": root, "state": state, "inventory": inventory, "grid": grid,
            "version": version, "cand1_digest": cand1_digest, "cand2_digest": cand2_digest,
            "admission2": admission2, "archive1": archive1, "row1": row1,
            "cand2_scene": cand2_scene, "cand1_scene": candidate1, "scene1": scene1,
            "placed0": placed0, "placed1": placed1, "placed2": placed2,
            "admission1": admission1, "archive2": archive2, "row2": row2}


def test_formal_wide_contacts_read_physical_originals(tmp_path: Path) -> None:
    world = _formal_world(tmp_path)
    contacts = fc._read_wide("prefix", world["state"], world["root"], world["inventory"])
    assert contacts.route == "prefix" and contacts.origin == "development"
    # One rejected revision, two admitted samples and two candidate edits.
    assert len(contacts.samples) == 5
    assert all(s.source.origin == "development" for s in contacts.samples)
    digests = {s.input_digest for s in contacts.samples}
    assert world["cand1_digest"] in digests and world["cand2_digest"] in digests
    assert world["placed0"].sample.input_digest in digests
    assert world["placed1"].sample.input_digest in digests
    assert world["placed2"].sample.input_digest in digests
    grid = world["grid"]
    version = world["version"]
    assert scene_signature(world["cand2_scene"], grid, version).digest in contacts.touched
    assert scene_signature(world["cand1_scene"], grid, version).digest in contacts.touched
    assert world["placed0"].sample.input_digest in contacts.touched
    # A rejected material keeps its released scene; admitted ones keep the source.
    rejected, = (s for s in contacts.samples
                 if s.input_digest == world["placed0"].sample.input_digest)
    assert rejected.source.source == "w-000001" and rejected.source.family_id == "mechanism"
    admitted, = (s for s in contacts.samples
                 if s.input_digest == world["placed2"].sample.input_digest)
    assert admitted.source.source == "original_cells"


def test_formal_wide_contacts_reject_tampered_originals(tmp_path: Path) -> None:
    world = _formal_world(tmp_path)
    root, inventory = world["root"], dict(world["inventory"])

    # Changed revision scene geometry against its recorded signature.
    sample_path = root / "first/v0/sample.json"
    original = sample_path.read_bytes()
    doc = json.loads(original)
    feature = doc["initial"]["features"][1]
    feature["points"][0][0] += 1
    doc["placement"]["sample"]["scene"] = doc["initial"]
    sample_path.write_bytes(json.dumps(doc, sort_keys=True).encode())
    inventory["first/v0/sample.json"] = _digest(sample_path.read_bytes())
    with pytest.raises(ValueError, match="changed Wide contact"):
        fc._read_wide("prefix", world["state"], root, inventory)
    sample_path.write_bytes(original)
    inventory["first/v0/sample.json"] = _digest(original)

    # An unbound candidate edit: the recorded action no longer yields its GDS.
    archive = root / "first/worker/archive.json"
    original_archive = archive.read_bytes()
    tampered = json.loads(original_archive)
    tampered["action"]["delta"] = 9
    archive.write_bytes(json.dumps(tampered, sort_keys=True).encode())
    digest = _digest(archive.read_bytes())
    inventory["first/worker/archive.json"] = digest
    state = json.loads(json.dumps(world["state"]))
    state["evidence"][str(archive)] = digest
    state["batches"][0]["tasks"][0]["archive"]["digest"] = digest
    with pytest.raises(ValueError, match="candidate geometry"):
        fc._read_wide("prefix", state, root, inventory)
    archive.write_bytes(original_archive)
    inventory["first/worker/archive.json"] = _digest(original_archive)

    # Missing revision sample in the joint inventory.
    broken = dict(inventory)
    del broken["second/v0/sample.json"]
    with pytest.raises(ValueError, match="unbound Wide contact"):
        fc._read_wide("prefix", world["state"], root, broken)


def test_formal_wide_contacts_require_the_pinned_joint_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _formal_world(tmp_path)
    index = world["root"].parent / "pinned" / "index.json"
    data = {"root": str(world["root"]), "inventory": world["inventory"]}
    index.parent.mkdir()
    index.write_bytes(json.dumps(data).encode())
    pin = _digest(index.read_bytes())
    expected = fc._read_wide("prefix", world["state"], world["root"], world["inventory"])
    calls: list[tuple[Path, str]] = []

    def restore(path: Path, digest: str) -> Any:
        calls.append((path, digest))
        assert path == index and digest == pin
        return SimpleNamespace(state=world["state"])

    monkeypatch.setattr(fc, "restore_joint", restore)
    contacts = fc.formal_wide_contacts("prefix", index, pin)
    assert calls == [(index, pin)]
    assert contacts == expected
    with pytest.raises(ValueError, match="differs from its pin"):
        fc.formal_wide_contacts("prefix", index, "0" * 64)
    assert calls == [(index, pin)]
    prefix_path = index.parent / "prefix.json"
    prefix_path.write_bytes(index.read_bytes())
    with pytest.raises(ValueError, match="joint index"):
        fc.formal_wide_contacts("prefix", prefix_path, pin)


def test_published_branch_extras_are_exact_and_strict(tmp_path: Path) -> None:
    storage = tmp_path / "W"
    views = storage / "memory" / "views"
    views.mkdir(parents=True)
    view_id = "a" * 64
    view_sha = _digest(b"view")
    (views / f"{view_id}.json").write_bytes(b"view")
    record = ["s" * 64, str(storage / "memory"),
              {"view_id": view_id, "view_digest": view_sha}, {}, [], "p" * 64,
              str(storage / "prefix.json"), "d" * 64, ""]
    branch = storage / "branch.json"
    branch.write_bytes(json.dumps(record).encode())
    assert fc._published_extras(storage) == {
        "branch.json": _digest(branch.read_bytes()),
        f"memory/views/{view_id}.json": view_sha,
    }
    (views / f"{view_id}.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="joint evidence changed"):
        fc._published_extras(storage)
    (views / f"{view_id}.json").write_bytes(b"view")
    (views / ("b" * 64 + ".json")).write_bytes(b"extra")
    with pytest.raises(ValueError, match="joint evidence changed"):
        fc._published_extras(storage)


def test_formal_wide_contacts_reject_storage_without_published_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = tmp_path / "index.json"
    index.write_bytes(json.dumps({"version": 1, "prefix": str(tmp_path / "prefix.json"),
                                  "outputs": {}}).encode())
    pin = _digest(index.read_bytes())

    def broken(path: Path, digest: str) -> Any:
        raise ValueError("joint evidence changed")

    monkeypatch.setattr(fc, "restore_joint", broken)
    with pytest.raises(ValueError, match="joint evidence changed"):
        fc.formal_wide_contacts("prefix", index, pin)


def _paired_index(tmp_path: Path) -> tuple[Path, str, dict[str, Any]]:
    prefix, index_sha = "a" * 64, "b" * 64
    pair: dict[str, Any] = {
        "formal": True, "controlled": False, "pending": "", "prefix": prefix,
        "index_sha": index_sha,
        "selection": {
            "claim": {
                "rule_bundle": "rb",
                "source": {"input_digest": "1" * 64},
                "evidence": [{"path": "/e", "sha256": "2" * 64}],
                "prefix": {"digest": prefix, "index_sha": index_sha,
                           "commit": "3" * 64, "snapshot": "4" * 64},
            },
            "prefix_digest": prefix, "commit": "3" * 64, "snapshot": "4" * 64,
        },
        "booking": {"inputs": ["5" * 64, "6" * 64], "manifest": "7" * 64,
                    "base_commit": "3" * 64, "base_snapshot": "4" * 64},
        "design": {"rule_bundle": "rb"},
        "manifest": {"digest": "7" * 64, "index_sha": index_sha,
                     "prefix_digest": prefix, "registration_sha256": "8" * 64},
        "freeze": {"manifest_digest": "7" * 64, "registration_sha256": "8" * 64,
                   "prefix_digest": prefix, "index_sha": index_sha,
                   "commit": "3" * 64, "p09_evidence": "9" * 64},
        "stages": {
            "C": {"initial": {"gds_sha256": "c" * 64, "report_digest": "d" * 64,
                              "action_digest": "", "rule_bundle": "rb"},
                  "final": {"gds_sha256": "e" * 64, "report_digest": "f" * 64,
                            "action_digest": "0" * 64, "rule_bundle": "rb"}},
            "T": {"initial": {"gds_sha256": "1" * 63 + "a", "report_digest": "2" * 63 + "b",
                              "action_digest": "", "rule_bundle": "rb"},
                  "final": {"gds_sha256": "3" * 63 + "c", "report_digest": "4" * 63 + "d",
                            "action_digest": "0" * 64, "rule_bundle": "rb"}},
        },
        "p09": {"evidence": "ab" * 32, "evidence_digest": "ab" * 32, "cases_digest": "cd" * 32,
                "plan_digest": "ef" * 32, "permits_digest": "12" * 32,
                "scope_digest": "34" * 32, "query_digest": "56" * 32,
                "rescore_audit": "", "touched_identities": ["touched-id"]},
        "artifacts": {"evidence-archive/evidence-00021/candidate": "78" * 32},
        "ledger": {"registration": "9a" * 32, "pairs": {"p": "bc" * 32},
                   "rows": [{"identity": "de" * 32}], "published": {"p": "f0" * 32}},
        "counts": {"planned": 1},
    }
    path = tmp_path / "D" / "index.json"
    path.parent.mkdir()
    path.write_bytes(json.dumps(pair).encode())
    return path, _digest(path.read_bytes()), pair


def test_formal_paired_contacts_disclose_recorded_digests(tmp_path: Path) -> None:
    index, digest, pair = _paired_index(tmp_path)
    prefix, index_sha = pair["prefix"], pair["index_sha"]
    drs, held = fc.formal_paired_contacts(index, digest, prefix=prefix, index_sha=index_sha)
    assert drs.route == "DRS" and drs.origin == "development" and not drs.samples
    assert held.route == "validation" and held.origin == "acceptance" and not held.samples
    for value in ("1" * 64, "2" * 64, "5" * 64, "6" * 64, "c" * 64, "e" * 64, "0" * 64,
                  "1" * 63 + "a", "78" * 32, "bc" * 32, "de" * 32, "f0" * 32, "touched-id"):
        assert value in drs.touched
    assert not ({"cd" * 32, "ab" * 32, "ef" * 32, "12" * 32, "34" * 32, "56" * 32}
                & drs.touched)
    assert {"ab" * 32, "cd" * 32, "ef" * 32, "12" * 32, "34" * 32, "56" * 32} == held.touched
    with pytest.raises(ValueError, match="differs from its pin"):
        fc.formal_paired_contacts(index, "0" * 64, prefix=prefix, index_sha=index_sha)
    with pytest.raises(ValueError, match="unbound paired"):
        fc.formal_paired_contacts(index, digest, prefix="0" * 64, index_sha=index_sha)
    for field, replacement in (("pending", "waiting"), ("formal", False),
                               ("controlled", True)):
        changed = dict(pair)
        changed[field] = replacement
        index.write_bytes(json.dumps(changed).encode())
        with pytest.raises(ValueError, match="paired"):
            fc.formal_paired_contacts(index, _digest(index.read_bytes()),
                                      prefix=prefix, index_sha=index_sha)


def _formal_views(tmp_path: Path, *, formal: bool = True, stalled: bool = True,
                  evidence_sha: str = "") -> Any:
    tmp_path = tmp_path.resolve()
    tmp_path.mkdir(parents=True, exist_ok=True)
    registration = tmp_path / "policy.json"
    prefix = tmp_path / "prefix.json"
    prefix.write_bytes(b"{}")
    registration.write_bytes(json.dumps({
        "formal": formal, "controlled": not formal, "system": SYSTEM_NAME,
        "path": str(prefix), "prefix": "a" * 64, "index_sha": "b" * 64,
    }).encode())
    index = tmp_path / "D-index.json"
    index.write_bytes(b"{}")
    wide = SimpleNamespace(registration=registration, policy_digest=_digest(registration.read_bytes()),
                           stalled=stalled, index=tmp_path / "W-prefix.json",
                           evidence_sha=evidence_sha, bill=SimpleNamespace(prefix="a" * 64))
    drs = SimpleNamespace(index=index, digest=_digest(index.read_bytes()))
    return SimpleNamespace(wide=wide, drs=drs)


def test_check_formal_contacts_uses_the_pinned_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from .test_e2 import setup_groups

    base = tmp_path.resolve()
    (base / "e2").mkdir()
    plans, _, _, _ = setup_groups(base / "e2")
    views = _formal_views(base / "views")
    calls: list[tuple[str, Path, str]] = []

    def wide(route: str, index: Path, index_sha: str) -> _Contacts:
        calls.append((route, index, index_sha))
        return _Contacts(route, (), frozenset())

    paired_calls: list[tuple[Path, str, str, str]] = []

    def paired(index: Path, digest: str, *, prefix: str, index_sha: str) -> tuple[_Contacts, _Contacts]:
        paired_calls.append((index, digest, prefix, index_sha))
        return (_Contacts("DRS", (), frozenset()),
                _Contacts("validation", (), frozenset(), "acceptance"))

    monkeypatch.setattr(fc, "formal_wide_contacts", wide)
    monkeypatch.setattr(fc, "formal_paired_contacts", paired)
    _check_formal_contacts(plans[0], cast(BranchViews, views))
    assert calls == [("prefix", checked_path(base / "views" / "index.json"), "b" * 64)]
    assert paired_calls == [(views.drs.index, views.drs.digest, "a" * 64, "b" * 64)]

    # A leaking formal contact fails the same E01 disclosure check.
    material = plans[0].plan.split.materials[0].material
    sneaky = cast(Any, material)
    from dataclasses import replace as dc_replace

    leak = dc_replace(sneaky, source=dc_replace(sneaky.source, origin="development"))
    monkeypatch.setattr(fc, "formal_wide_contacts",
                        lambda route, index, sha: _Contacts(route, (leak,), frozenset()))
    with pytest.raises(ValueError, match="learning contact"):
        _check_formal_contacts(plans[0], cast(BranchViews, views))

    monkeypatch.setattr(fc, "formal_wide_contacts", wide)
    not_formal = _formal_views(base / "other", formal=False)
    with pytest.raises(ValueError, match="not a formal branch registration"):
        _check_formal_contacts(plans[0], cast(BranchViews, not_formal))
    unpinned = _formal_views(base / "live", stalled=False, evidence_sha="")
    with pytest.raises(ValueError, match="unpinned formal Wide evidence"):
        _check_formal_contacts(plans[0], cast(BranchViews, unpinned))


def test_inventory_routes_formal_views_to_formal_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rsi_eda.evaluation import e2 as e2mod
    from rsi_eda.evaluation.formal_branches import FormalBranchViews

    fake = _formal_views(tmp_path / "views")
    fake.wide.bill = SimpleNamespace(prefix="a" * 64)
    fake.drs.bill = SimpleNamespace(prefix="a" * 64)
    views = FormalBranchViews(cast(Any, fake.wide), cast(Any, fake.drs))
    key = "c" * 32
    base = (tmp_path / "reg").resolve()
    archive, pins = base / "archive", base / "pins"
    for path in (archive / key / "sessions", archive / key / "attempts",
                 pins / (key + ".sessions"), pins / (key + ".attempts")):
        path.mkdir(parents=True)
    plan = SimpleNamespace(
        registry=SimpleNamespace(archive=archive, pins=pins),
        ref=SimpleNamespace(key=key),
        plan=SimpleNamespace(allocation=SimpleNamespace(shares=(
            SimpleNamespace(source=fake.wide.bill), SimpleNamespace(source=fake.drs.bill)))))
    called: list[tuple[object, object]] = []
    monkeypatch.setattr(e2mod, "_check_formal_contacts",
                        lambda p, v: called.append((p, v)))
    group = SimpleNamespace(plan=plan, rows=(), observations=())
    e2mod._inventory(cast(Any, group), cast(Any, views))
    assert called == [(plan, views)]
