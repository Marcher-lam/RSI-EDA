"""M99 contract: one-command acceptance of single-pair repair and regressions."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from rsi_eda.synthetic.acceptance import accept_pair

_TOOL = '''#!{python}
import sys
import klayout.db as db
import klayout.rdb as rdb

if sys.argv[1:] == ["-v"]:
    print("KLayout 0.30.14")
    sys.exit(0)
args = sys.argv[1:]
source = next(a[len("in_gds="):] for a in args if a.startswith("in_gds="))
target = next(a[len("report_file="):] for a in args if a.startswith("report_file="))
layout = db.Layout()
layout.read(source)
cell = layout.top_cell()
layer_index = layout.layer_indexes()[0]
u = layout.dbu
objects = []
for shape in cell.each_shape(layer_index):
    box = shape.bbox()
    props = layout.properties(shape.prop_id)
    objects.append((props[0][1], box.left, box.bottom, box.right, box.top))
database = rdb.ReportDatabase("OFFLINE M99")
database.top_cell_name = cell.name
report_cell = database.create_cell(cell.name)
category = database.create_category("TEST.S.1")
for role_a, ax0, ay0, ax1, ay1 in objects:
    if not role_a.startswith("left"):
        continue
    for role_b, bx0, by0, bx1, by1 in objects:
        if not role_b.startswith("right"):
            continue
        lo = max(ay0, by0)
        hi = min(ay1, by1)
        gap = bx0 - ax1
        if 0 < gap < 9 and hi > lo:
            lhs = db.DEdge(ax1 * u, hi * u, ax1 * u, lo * u)
            rhs = db.DEdge(bx0 * u, lo * u, bx0 * u, hi * u)
            database.create_item(report_cell, category).add_value(db.DEdgePair(lhs, rhs))
database.save(target)
'''

BASE_OBJECTS = {
    "left_a": {"x0": 0, "y0": 0, "x1": 10, "y1": 12},
    "right_a": {"x0": 14, "y0": 2, "x1": 26, "y1": 14},
    "left_b": {"x0": 0, "y0": 20, "x1": 10, "y1": 32},
    "right_b": {"x0": 14, "y0": 22, "x1": 26, "y1": 34},
}


def _write_profile(tmp_path: Path) -> Path:
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL.format(python=sys.executable))
    tool.chmod(0o700)
    deck = tmp_path / "deck.lydrc"
    deck.write_bytes(b"offline deck\n")
    digest = sha256(deck.read_bytes()).hexdigest()

    def process(top: str) -> dict[str, object]:
        identity = dict(
            klayout_path=str(tool),
            klayout_version="0.30.14",
            deck_sha256=digest,
        )
        return {
            **identity,
            "approval_source": "offline/approval",
            "permission_source": "offline/permission",
            "top_cell": top,
            "dbu_nm": "1",
            "grid_dbu": 1,
            "grid_origin_dbu": [0, 0],
            "layer": 71,
            "datatype": 3,
            "spacing_rule": "TEST.S.1",
            "scope": "full",
            "observed": {
                **identity,
                "source": "offline/probe",
                "deck_path": str(deck),
                "spacing_rules": [["TEST.S.1", 71, 3]],
            },
        }

    exploration = {
        "registration": "M09-offline",
        "attempt_id": 1,
        "acceptance": "target_strict",
        "snapshot": "empty",
        "process": process("PAIR"),
        "catalog": ["TEST.S.1"],
        "grid_policy": {"rule_bundle": "fixture", "x_period": 2, "y_period": 1},
        "pair": {
            "task": {
                "run_id": "m99", "batch_id": "batch", "task_id": "pair",
                "revision": 1, "family_id": "family", "root_seed": 99,
            },
            "profile": {
                "cell_id": "sample", "template_version": "pair-v1",
                "sampler_version": "declared-v1", "source": "offline",
                "source_license": "offline", "material_digest": "a" * 64,
                "grid": {"dbu_pm": 1000, "step": 1, "origin_x": 0,
                         "origin_y": 0, "rounding": "exact"},
                "rule_bundle": "fixture", "top": "PAIR", "layer": 71,
                "datatype": 3, "rule": "TEST.S.1", "tolerance_dbu": 0,
                "grant": {"owner": "PAIR", "definition": "rect", "layer": 71,
                          "datatype": 3, "action": "translate_x",
                          "placements": ["right_route"]},
                "partitions": ["net1", "net2"],
                "bounds": {"x0": 0, "y0": 0, "x1": 40, "y1": 20},
                "max_dx": 8,
                "budget": {"max_actions": 1, "max_drc": 3, "timeout_s": 30},
                "allowed_incidental": [],
            },
            "left": {"x0": 0, "y0": 0, "x1": 10, "y1": 12},
            "right": {"x0": 20, "y0": 2, "x1": 32, "y1": 14},
            "move_role": "right_route", "dx": -6, "target_id": "spacing",
            "window": {"x0": 10, "y0": 2, "x1": 14, "y1": 12},
            "interval": {"lo": 3, "hi": 11},
            "min_count": 1, "max_count": 1,
        },
        "move": {"role": "right_route", "action": "translate_x", "dx": 5},
        "endpoints": [
            {"role": role, "x": x, "y": y}
            for role, x in (("left_route", 5), ("right_route", 20))
            for y in (4, 8)
        ],
        "xor_limit_dbu2": 200,
        "docker": None,
        "reference": {"role": "right_route", "action": "translate_x", "dx": 6, "fee": 2},
    }
    repair = {
        "registration": "M20-offline",
        "config_version": "m99-repair-v1",
        "attempt_id": 2,
        "task": {
            "run_id": "m99", "batch_id": "batch", "task_id": "fixture",
            "revision": 1, "family_id": "family", "root_seed": 99,
        },
        "process": process("PAIR4"),
        "catalog": ["TEST.S.1"],
        "docker": None,
        "budget": {"max_drc": 3, "timeout_s": 30},
        "layout": {
            "top": "PAIR4", "layer": 71, "datatype": 3, "dbu_pm": 1000,
            "objects": BASE_OBJECTS,
        },
        "targets": [
            {
                "target_id": "t-a", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 2, "x1": 14, "y1": 12},
                "interval": {"lo": 2, "hi": 12},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_a", "right_a"], "expect": "violation",
            },
            {
                "target_id": "t-b", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 22, "x1": 14, "y1": 32},
                "interval": {"lo": 22, "hi": 32},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_b", "right_b"], "expect": "violation",
            },
        ],
        "assignment": ["t-a", "t-b"],
        "fixed_roles": ["left_a", "left_b"],
        "editable_roles": ["right_a", "right_b"],
        "max_dx": 8,
        "grid_step": 1,
        "bounds": {"x0": 0, "y0": 0, "x1": 40, "y1": 40},
        "partitions": [["left_a"], ["right_a"], ["left_b"], ["right_b"]],
        "endpoints": [
            {"role": "left_a", "x": 5, "y": 4},
            {"role": "left_a", "x": 5, "y": 8},
            {"role": "right_a", "x": 20, "y": 4},
            {"role": "right_a", "x": 20, "y": 8},
            {"role": "left_b", "x": 5, "y": 24},
            {"role": "left_b", "x": 5, "y": 28},
            {"role": "right_b", "x": 20, "y": 24},
            {"role": "right_b", "x": 20, "y": 28},
        ],
    }
    profile = {
        "registration": "M99-offline",
        "config_version": "m99-acceptance-v1",
        "exploration": exploration,
        "repair": repair,
    }
    path = tmp_path / "m99-profile.json"
    path.write_text(json.dumps(profile))
    return path


def test_accepted_pair(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    out = tmp_path / "acceptance"
    run = accept_pair(profile, out)

    assert run.registration == "M99-offline"
    assert run.config_version == "m99-acceptance-v1"
    assert run.exploration.outcome == "REPAIRED"
    assert run.exploration.commit == "NOT_REQUESTED"
    assert (run.exploration.g1, run.exploration.g2) == ("ADMITTED", "PASSED")
    assert run.reference.outcome == "REPAIRED"
    assert run.reference.commit == "NOT_REQUESTED"
    for trial in (run.exploration, run.reference):
        for stage in ("baseline", "initial", "candidate"):
            check = trial.checks[stage]
            assert check["status"] == "VERIFIED"
            assert check["verification_id"] and check["report_sha256"] and check["gds_sha256"]
    assert (
        run.exploration.checks["candidate"]["gds_sha256"]
        != run.reference.checks["candidate"]["gds_sha256"]
    )
    assert run.qualification.status == "ADMITTED"
    assert run.qualification.solvable and run.qualification.reference_cost == 2
    assert run.qualification.reason == "reference_verified"
    assert run.delivery.status == "DELIVERED"
    assert run.delivery.outcome == "REPAIRED"
    assert run.delivery.accepted_event_id == "accept-a"
    assert run.delivery.gds_path is not None
    accepted_digest = run.delivery.gds_sha256
    assert accepted_digest is not None
    assert sha256(Path(run.delivery.gds_path).read_bytes()).hexdigest() == accepted_digest
    assert run.replay.ok
    assert run.replay.accepted == 1 and run.replay.rejected == 3
    assert run.replay.submit_statuses == (
        "INVALID", "ACCEPTED", "REJECTED", "REJECTED",
    )
    state_doc = json.loads((out / "repair-state" / "state.json").read_text())
    assert run.replay.parent_digest == state_doc["parent_digest"]
    assert run.replay.revision == state_doc["revision"]
    assert state_doc["accepted"][0]["event_id"] == "accept-a"
    assert state_doc["accepted"][0]["candidate_digest"] == accepted_digest
    summary = json.loads((out / "acceptance.json").read_text())
    assert summary["registration"] == "M99-offline"
    assert summary["config_version"] == "m99-acceptance-v1"
    assert summary["command"][1:3] == ["-m", "rsi_eda.synthetic.acceptance"]
    assert summary["qualification"]["actor_view"]["solvability"] == "solvable"
    assert summary["repair"]["candidate_a"]["delta"]["removed"]
    assert summary["repair"]["fees"]["steps"]["charged"] == 2
    assert summary["repair"]["fees"]["initial_charges"]
    assert summary["repair"]["delivery"]["report_path"] is not None
    assert summary["reference"]["delta"] is not None
    assert {item["code"] for item in summary["results"]} == {
        "A01", "A02", "A07", "A08", "A09", "A10",
    }
    assert all(item["ok"] for item in summary["results"])
    assert (out / "exploration" / "baseline" / "report.lyrdb").is_file()
    assert (out / "reference" / "candidate" / "layout.gds").is_file()


def test_refuse_and_retain(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    out = tmp_path / "acceptance"
    run = accept_pair(profile, out)
    results = {item.code: item for item in run.results}

    assert set(results) == {"A01", "A02", "A07", "A08", "A09", "A10"}
    assert all(item.ok for item in run.results)
    a02 = results["A02"].detail
    for token in (
        "missing=REJECTED", "missing_marker", "wrong_site", "wrong_roles",
        "ambiguous", "too_many", "extra=REJECTED", "incidental",
    ):
        assert token in a02
    a07 = results["A07"].detail
    for token in (
        "missing_report=UNVERIFIED", "report_changed=INVALID",
        "gds_changed=INVALID", "scope=UNVERIFIED", "catalog=UNVERIFIED",
    ):
        assert token in a07
    a08 = results["A08"].detail
    for token in ("delete=REJECTED", "short=REJECTED", "detached=REJECTED",
                  "cumulative", "cumulative XOR"):
        assert token in a08
    a09 = results["A09"].detail
    assert "strict=REJECTED/target_retained" in a09
    assert "block=ADVANCE/count_decreased/complete=False" in a09
    assert "move_strict=new_location" in a09 and "move_block=new_location" in a09
    assert "count_drop=REJECTED/new_location/removed=2/added=1" in a09
    a10 = results["A10"].detail
    assert "replaced=INVALID" in a10 and "candidate artifact changed" in a10
    assert "accept=ACCEPTED" in a10
    assert "stale=REJECTED/stale parent" in a10
    assert "reject=REJECTED/new_location" in a10
    assert "delivered_equals_accepted=True" in a10
    assert "['replaced-after-verify', 'stale-permit', 'reject-b']" in a10
    assert "replay=True" in a10
    state_doc = json.loads((out / "repair-state" / "state.json").read_text())
    assert [item["event_id"] for item in state_doc["accepted"]] == ["accept-a"]
    assert [item["event_id"] for item in state_doc["failures"]] == [
        "replaced-after-verify", "stale-permit", "reject-b",
    ]
    assert run.delivery.status == "DELIVERED"
    assert run.delivery.accepted_event_id == "accept-a"
    assert [item.event_id for item in run.delivery.failures] == [
        "replaced-after-verify", "stale-permit", "reject-b",
    ]
    assert run.delivery.gds_path is not None
    delivered = Path(run.delivery.gds_path).read_bytes()
    assert sha256(delivered).hexdigest() == state_doc["accepted"][0]["candidate_digest"]
    assert run.replay.ok and run.replay.accepted == 1 and run.replay.rejected == 3
