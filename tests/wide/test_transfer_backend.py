from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import judge
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide.catalog import register_template
from rsi_eda.wide.mechanism_backend import Action, Environment, box
from rsi_eda.wide.transfer import ResolvedScene, sample_transfer
from rsi_eda.wide.transfer_backend import TransferEnvironment, edit_transfer, open_transfer
from .test_transfer import fixture


def sample(tmp_path: Path, remote: bool = False, via: int = 21) -> tuple[ResolvedScene, TransferEnvironment]:
    b = fixture(tmp_path / "sample")
    if remote or via != 21:
        copies = b.material.copies
        material = replace(b.material, members=tuple(
            replace(m, layer=via) if m.name == "cut" else m for m in b.material.members
        ))
        if remote:
            material = replace(material, copies=(*copies[:2], replace(copies[2], dx=90, dy=50)))
        source = replace(b.template.source, material_digest=material.digest)
        permissions = replace(b.permissions, development=(source,))
        template = register_template(b.template.spec, source, permissions)
        b = replace(b, material=material, template=template, permissions=permissions,
                    registry=replace(b.registry, sources=(source,)))
    ledger = Ledger("test", {"drc": 3}, seconds=30)
    scene = sample_transfer(b.template, b.seeds.rows[0], b, ledger)
    physical = Environment(
        b.template, b.permissions, b.rule, ledger, b.charge, tmp_path / "edits",
        Rect(-10, -10, 120, 100), 8,
        (Endpoint("i0001_pad", 34, 6), Endpoint("i0002_pad", 96, 34), Endpoint("wall", 2, 2)),
    )
    return scene, TransferEnvironment(physical, b)


def test_transfer_all_instances(tmp_path: Path) -> None:
    scene, env = sample(tmp_path)
    parent = open_transfer(scene, env)
    action = Action("i0001_pad", "move_left", 4, scene.gds_sha256, 1)
    result = edit_transfer(scene, action, parent, env)
    roles = {f.role: f for f in result.scene.features}
    assert box(roles["i0001_pad"]) == Rect(21, 0, 40, 12)
    assert box(roles["i0002_pad"]) == Rect(90, 21, 102, 40)
    assert all(roles[f.role] == f for f in scene.initial.features if f.role not in scene.affected)
    assert sha256(result.report.gds.read_bytes()).hexdigest() == result.verification.candidate_digest
    assert result.verification.parent_gds_sha256 == scene.gds_sha256
    assert result.verification.hard_status == "PASSED"
    assert judge(result.verification, parent.policy).task_complete
    assert env.physical.ledger.balance("drc").completed == 3


def test_transfer_remote_failure(tmp_path: Path) -> None:
    scene, env = sample(tmp_path, remote=True)
    parent = open_transfer(scene, env)
    action = Action("i0001_pad", "move_right", 4, scene.gds_sha256, 1)
    blocked = replace(env, binding=replace(env.binding, fixed=("i0002_pad",)))
    with pytest.raises(ValueError, match="protected_placement"):
        edit_transfer(scene, action, parent, blocked)
    with pytest.raises(ValueError, match="mapping"):
        edit_transfer(replace(scene, affected=()), action, parent, env)
    assert env.physical.ledger.balance("drc").charged == 2
    result = edit_transfer(scene, action, parent, env)
    verdict = judge(result.verification, parent.policy)
    assert result.verification.hard_status == "PASSED"
    assert verdict.decision == "REJECTED" and verdict.reason == "new_location"
    assert verdict.added == 1 and verdict.retained == 1
    assert any("90,44" in marker or "102,44" in marker for marker in result.report.markers)
    assert env.physical.ledger.balance("drc").completed == 3


def test_unknown_anchor_or_changed_parent_stops_before_drc(tmp_path: Path) -> None:
    scene, env = sample(tmp_path)
    parent = open_transfer(scene, env)
    action = Action("i0001_pad", "move_left", 4, scene.gds_sha256, 1)
    incomplete = replace(env, physical=replace(env.physical, endpoints=env.physical.endpoints[:1]))
    with pytest.raises(ValueError, match="endpoint"):
        edit_transfer(scene, action, parent, incomplete)
    copy = tmp_path / "altered.gds"
    copy.write_bytes(parent.report.gds.read_bytes() + bytes(4))
    stale = replace(parent, report=replace(parent.report, gds=copy))
    with pytest.raises(ValueError, match="parent"):
        edit_transfer(scene, action, stale, env)
    assert env.physical.ledger.balance("drc").charged == 2


def test_registered_via_layers_are_endpoints(tmp_path: Path) -> None:
    import json

    scene, env = sample(tmp_path, via=25)
    parent = open_transfer(scene, env)
    result = edit_transfer(scene, Action("i0001_pad", "move_left", 4, scene.gds_sha256, 1), parent, env)
    evidence = json.loads(result.report.report.with_name("projection.json").read_bytes())
    assert [ep["layer"] for ep in evidence["endpoints"]] == [25, 25]
