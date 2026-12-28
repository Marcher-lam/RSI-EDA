"""Offline driver tests: fake gateway only; no real tool or formal P write."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest

from rsi_eda.drs import formal_driver
from rsi_eda.drs.formal_driver import Driver
from rsi_eda.block.environment import Installation
from rsi_eda.drs.formal_runtime import BOUNDARIES
from .test_formal_adapter import FakeGateway, _materials, _reports
from .test_formal_p99 import (
    _claim,
    _design,
    _evidence,
    _formal_prefix,
    _write_registration,
)
from .test_settlement import seeded

V8_PREFIX = Path(
    "/Users/marcher/Developer/RSI-EDA-workspace/evidence/"
    "RSI-EDA-w10-actor-r7-v8.d97MU4rW/results-g06-w10-rsi-v8/original/prefix.json")
V8_DIGEST = "207079c0d3c1b8a80fad4c3395c4a865deb2163646e622ae27919f7095e559cb"
V8_INDEX_SHA = "8ce8cba65101da1854a3c2ae7e96faa14144d24a2dff79e2dab1f9d5297b2977"


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _design_doc() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(json.dumps(asdict(_design()))))


def _base_config(root: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "scope": "g07-formal-p99-rt-v8-test",
        "operator": "S0-acceptance-executor/g07-formal-p99-rt-v8-test",
        "prefix": {"path": str(V8_PREFIX), "digest": V8_DIGEST,
                   "index_sha": V8_INDEX_SHA},
        "claim_registration": "",
        "authorization": "pending-user-and-s0-formal-p99-rt-v8-test",
        "tools": list(BOUNDARIES),
        "permits": [],
        "policy": {"required_drc": 4, "max_repeats": 1, "allow_add": False,
                   "learn_refuted": True, "retries": 0, "rebuilds": 0},
        "budget": {"drc": 4, "api": 0, "program": 0, "preview": 0, "measure": 0,
                   "sanity": 0, "time_seconds": 360},
        "time_limits": {"prepare_seconds": 45, "service_seconds": 270,
                        "claim_to_terminal_seconds": 360},
        "design": _design_doc(),
        "booking": {"pair_id": "p1", "claim_id": "claim-1", "block": "block-1",
                    "inputs": ["input-1"], "required_drc": 4, "repeat": 1, "seed": 7},
        "output": "formal-v8-test",
        "allowed_roots": ["."],
        "adapter": None,
    }
    config.update(overrides)
    return config


def _write_config(root: Path, config: dict[str, Any]) -> None:
    (root / "driver").mkdir(parents=True, exist_ok=True)
    (root / "driver" / "config.json").write_text(
        json.dumps(config, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def _approvals(root: Path, scope: str, operator: str, key: str
               ) -> tuple[Path, Path]:
    paths: dict[str, Path] = {}
    for role, thread in (("user", "thread-user-rt"), ("s0", "thread-s0-rt")):
        grant = ("批准 r7 单次尝试" if role == "user"
                 else "S0 独立签核通过 r7 单次尝试")
        body_text = f"scope {scope} request {key} operator {operator}\n\n{grant}\n"
        md = (f"[{role}](codex://threads/{thread}) · MSG · MSG\n\n"
              f"{body_text}").encode()
        md_path = root / f"{role}.md"
        md_path.write_bytes(md)
        row = {"approved": True, "pending": False, "decision": "approve_execution",
               "role": role, "scope": scope, "operator": operator,
               "request_sha256": key, "attempts": 1, "retry": 0,
               "source": thread, "grant": grant,
               "statement_sha256": _sha(md)}
        jp = root / f"{role}.json"
        jp.write_bytes(json.dumps(row, sort_keys=True).encode())
        paths[role] = jp
    return paths["user"], paths["s0"]


def test_driver_freeze_check_preview_v8_stalled(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    _write_config(root, _base_config(root))
    driver = Driver(root)
    row = driver.freeze()
    assert row["scope"] == "g07-formal-p99-rt-v8-test"
    assert row["status"] == "PENDING_USER_AND_S0_APPROVALS"
    assert row["claim_status"] == "STALLED"
    assert "eligible claim" in row["missing"]
    assert row["approvals_present"] is False
    assert row["formal_output_created"] is False
    assert row["prefix_digest"] == V8_DIGEST and row["index_sha"] == V8_INDEX_SHA
    request = json.loads((root / "pending/request.json").read_bytes())
    assert request["approved"] is False
    assert request["attempts"] == 1 and request["retry"] == 0
    assert request["claim_registration"]["prefix_facts"]["queues_claims"] == 0
    assert request["claim_registration"]["claim_status"] == "STALLED"
    assert not (root / "formal-v8-test").exists()
    summary = driver.check()
    assert summary["request_sha256"] == row["request_sha256"]
    assert summary["claim_status"] == "STALLED"
    assert summary["approved"] is False
    assert driver.preview() == summary
    request_path = root / "pending/request.json"
    original = request_path.read_bytes()
    request_path.write_bytes(original + b" ")
    with pytest.raises(ValueError):
        driver.check()
    request_path.write_bytes(original)
    original_config = (root / "driver/config.json").read_bytes()
    cfg = json.loads(original_config)
    cfg["design"]["criteria"] = "changed criteria"
    _write_config(root, cfg)
    with pytest.raises(ValueError):
        driver.check()
    (root / "driver/config.json").write_bytes(original_config)
    template = root / "pending/approval-template.user.json"
    original_template = template.read_bytes()
    node = json.loads(original_template)
    node["approved"] = True
    template.write_bytes(json.dumps(node).encode())
    with pytest.raises(ValueError):
        driver.check()
    template.write_bytes(original_template)
    assert driver.check()["request_sha256"] == row["request_sha256"]
    (root / "formal-v8-test").mkdir()
    with pytest.raises(ValueError):
        driver.check()


def _synthetic_root(root: Path) -> tuple[Driver, dict[str, Any], Any]:
    root.mkdir(parents=True, exist_ok=True)
    base_root = root / "base"
    base_root.mkdir()
    base, _, _, _ = seeded(base_root)
    prefix = _formal_prefix(root / "prefix-root", base)
    built = _materials(root)
    am = built.materials
    base_claim = _claim(prefix, _evidence(root))
    t_gds_sha = _sha(am.gds["T"].path.read_bytes())
    claim = replace(base_claim, source=replace(
        base_claim.source, input_digest=t_gds_sha))
    (root / "driver").mkdir(parents=True, exist_ok=True)
    _write_registration(root / "driver" / "claims.json", (claim,))
    entries = {name: {"path": str(asset.path), "sha256": str(asset.sha256)}
               for name, asset in am.assets.entries.items()}

    def table(mapping: Any) -> dict[str, str]:
        return {side: str(mapping[side].path) for side in ("C", "T")}

    adapter = {
        "assets": {"root": str(am.assets.root), "case": am.case,
                   "entries": entries, "missing": list(am.assets.missing)},
        "expected_install": json.loads(json.dumps(asdict(built.expected))),
        "scripts": table(am.scripts), "gds": table(am.gds),
        "reports": table(am.reports), "case": am.case,
        "workdir": str(am.workdir),
        "targets": [list(item) for item in am.targets],
    }
    config = _base_config(
        root, scope="g07-formal-p99-rt-synthetic",
        operator="S0-acceptance-executor/g07-formal-p99-rt-synthetic",
        prefix={"path": str(prefix.ref), "digest": prefix.prefix.digest,
                "index_sha": prefix.index_sha},
        claim_registration="claims.json",
        authorization=str(claim.authorization),
        permits=[{"seal_id": "dev", "purposes": ["selection", "learn"],
                  "async_transfer": True}],
        output="formal-synthetic-rt", adapter=adapter)
    config["booking"]["inputs"] = [
        t_gds_sha, _sha(am.gds["C"].path.read_bytes()),
        _sha(am.scripts["T"].path.read_bytes()),
        _sha(am.scripts["C"].path.read_bytes()),
    ]
    _write_config(root, config)
    return Driver(root), config, built


def test_driver_synthetic_claim_fake_gateway_e2e(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "drv"
    driver, _, built = _synthetic_root(root)
    row = driver.freeze()
    assert row["claim_status"] == "SELECTED"
    summary = driver.check()
    key = summary["request_sha256"]
    user, s0 = _approvals(root, summary["scope"], summary["operator"], key)
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    result = driver.execute(driver.request_path, user, s0, gateway=gateway)
    run = result["result"]
    assert run.supported == run.valid == 1 and run.spent == 4
    assert run.remaining == 0 and run.published is False
    methods = [call[0] for call in gateway.calls]
    assert methods.count("drc_report") == 4
    assert methods.count("measure_install") == 4
    index = root / "formal-synthetic-rt" / "index.json"
    assert index.is_file()
    node = json.loads(index.read_bytes())
    assert node["formal"] is True and node["controlled"] is False
    assert node["verdict"]["status"] == "SUPPORTED"
    assert len(node["verdict"]["reports"]) == 4
    assert node["prefix"] == row["prefix_digest"]
    assert node["manifest"]["digest"] == row["manifest_digest"]
    with pytest.raises(ValueError):
        driver.check()


def test_driver_execute_fail_closed_without_gateway_or_approvals(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "drv"
    driver, _, built = _synthetic_root(root)
    driver.freeze()
    summary = driver.check()
    key = summary["request_sha256"]
    user, s0 = _approvals(root, summary["scope"], summary["operator"], key)
    with pytest.raises(PermissionError):
        driver.execute(driver.request_path, user, s0)
    assert not (root / "formal-synthetic-rt").exists()
    bad = json.loads(user.read_bytes())
    bad["request_sha256"] = "0" * 64
    bad_path = root / "bad-user.json"
    bad_path.write_text(json.dumps(bad))
    bad_path.with_suffix(".md").write_bytes(user.with_suffix(".md").read_bytes())
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    with pytest.raises(ValueError):
        driver.execute(driver.request_path, bad_path, s0, gateway=gateway)
    assert gateway.calls == []
    assert not (root / "formal-synthetic-rt").exists()
    with pytest.raises(ValueError):
        driver.execute(driver.request_path, user, user, gateway=gateway)
    assert gateway.calls == []
    with pytest.raises(PermissionError):
        formal_driver.main(["--root", str(root), "--approved", str(user), str(s0),
                            "--request", str(driver.request_path), "--execute"])
    assert not (root / "formal-synthetic-rt").exists()


def test_driver_material_manifest_and_template_tamper(tmp_path: Path) -> None:
    root = tmp_path.resolve() / "drv"
    driver, _, built = _synthetic_root(root)
    driver.freeze()
    summary = driver.check()
    key = summary["request_sha256"]
    manifest_path = root / "pending" / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    node = json.loads(original_manifest)
    node["claim_status"] = "TAMPERED"
    manifest_path.write_bytes(json.dumps(node, sort_keys=True).encode() + b"\n")
    with pytest.raises(ValueError):
        driver.check()
    manifest_path.write_bytes(original_manifest)
    md_path = root / "pending" / "approval-template.user.md"
    original_md = md_path.read_bytes()
    md_path.write_bytes(original_md + b" extra text\n")
    with pytest.raises(ValueError):
        driver.check()
    md_path.write_bytes(original_md)
    tpl_json = root / "pending" / "approval-template.s0.json"
    original_tpl = tpl_json.read_bytes()
    tpl_json.write_bytes(original_tpl.replace(b'"pending":true', b'"pending":true,"x":1'))
    with pytest.raises(ValueError):
        driver.check()
    tpl_json.write_bytes(original_tpl)
    paths = [
        built.materials.scripts["C"].path,
        built.materials.gds["C"].path,
        built.materials.reports["T"].path,
        built.materials.assets.entries["deck"].path,
    ]
    for path in paths:
        assert path is not None
        original = path.read_bytes()
        path.write_bytes(original + b"tamper")
        with pytest.raises(ValueError):
            driver.check()
        path.write_bytes(original)
    assert driver.check()["request_sha256"] == key
    user, s0 = _approvals(root, summary["scope"], summary["operator"], key)
    script = built.materials.scripts["C"].path
    original_script = script.read_bytes()
    script.write_bytes(original_script + b"tamper")
    gateway = FakeGateway(expected=built.expected, reports=_reports(built))
    with pytest.raises(ValueError):
        driver.execute(driver.request_path, user, s0, gateway=gateway)
    assert gateway.calls == []
    assert not (root / "formal-synthetic-rt").exists()
    script.write_bytes(original_script)
    manifest_path.unlink()
    with pytest.raises(ValueError):
        driver.check()


def test_driver_rejects_coerced_config_and_bad_bindings(tmp_path: Path) -> None:
    base = tmp_path.resolve()

    def bad_config(name: str, mutate: Any) -> None:
        root = base / name
        root.mkdir(parents=True)
        cfg = _base_config(root)
        mutate(cfg)
        _write_config(root, cfg)
        with pytest.raises(ValueError):
            Driver(root).freeze()
        assert not (root / "pending").exists()

    def set_policy(key: str, value: Any) -> Any:
        def mutate(cfg: dict[str, Any]) -> None:
            cfg["policy"][key] = value
        return mutate

    bad_config("policy-allow-add", set_policy("allow_add", "false"))
    bad_config("policy-required", set_policy("required_drc", "4"))
    bad_config("design-measure", lambda c: c["design"].__setitem__("measure", [6]))
    bad_config("booking-drc", lambda c: c["booking"].__setitem__("required_drc", 5))
    bad_config("booking-pair", lambda c: c["booking"].__setitem__(
        "pair_id", "a/../../../escape"))
    bad_config("booking-pair-mismatch", lambda c: c["booking"].__setitem__("pair_id", "p2"))
    bad_config("budget-type", lambda c: c["budget"].__setitem__("api", "0"))
    bad_config("limit-type", lambda c: c["time_limits"].__setitem__(
        "service_seconds", "270"))
    bad_config("permits-stalled", lambda c: c.__setitem__(
        "permits", [{"seal_id": "dev", "purposes": ["selection"],
                     "async_transfer": True}]))

    def bad_synthetic(name: str, mutate: Any) -> None:
        root = base / name / "drv"
        driver, cfg, _ = _synthetic_root(root)
        mutate(cfg)
        _write_config(root, cfg)
        with pytest.raises(ValueError):
            Driver(root).freeze()
        assert not (root / "pending").exists()

    bad_synthetic("selected-no-permits", lambda c: c.__setitem__("permits", []))
    bad_synthetic("install-flag", lambda c: c["adapter"]["expected_install"].__setitem__(
        "read_only", "false"))
    bad_synthetic("asset-digest", lambda c: c["adapter"]["assets"]["entries"]["deck"]
                  .__setitem__("sha256", "0" * 64))
    bad_synthetic("asset-outside", lambda c: c["adapter"]["assets"].__setitem__(
        "root", str((base / "asset-outside").resolve())))
    bad_synthetic("claim-mismatch", lambda c: c["booking"].__setitem__(
        "claim_id", "other-claim"))


def test_driver_stalled_refused_and_approval_hardening(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    root = base / "stalled"
    root.mkdir(parents=True)
    _write_config(root, _base_config(root))
    driver = Driver(root)
    driver.freeze()
    summary = driver.check()
    key = summary["request_sha256"]
    user, s0 = _approvals(root, summary["scope"], summary["operator"], key)
    expected = Installation(
        image_tag="fake-image:rt", image_digest="0" * 64, klayout_version="0.30.14",
        python_version="3.12.14", dependencies=(("klayout", "0.30.14"),),
        benchmark_arg=str(root), mounted_root=str(root),
        fixed_deck_sha256="1" * 64, read_only=True, network_disabled=True)
    gateway = FakeGateway(expected=expected, reports={})
    with pytest.raises(PermissionError, match="STALLED"):
        driver.execute(driver.request_path, user, s0, gateway=gateway)
    assert gateway.calls == []
    assert not (root / "formal-v8-test").exists()
    root2 = base / "selected" / "drv"
    driver2, _, built2 = _synthetic_root(root2)
    driver2.freeze()
    summary2 = driver2.check()
    key2 = summary2["request_sha256"]
    user2, s02 = _approvals(root2, summary2["scope"], summary2["operator"], key2)
    weak_md = (f"[user](codex://threads/thread-user-rt) · MSG · MSG\n\n"
               f"scope {summary2['scope']} request {key2} "
               f"operator {summary2['operator']}\n\n批\n").encode()
    weak = json.loads(user2.read_bytes())
    weak["grant"] = "批"
    weak["statement_sha256"] = _sha(weak_md)
    user2.write_bytes(json.dumps(weak, sort_keys=True).encode())
    user2.with_suffix(".md").write_bytes(weak_md)
    gateway2 = FakeGateway(expected=built2.expected, reports=_reports(built2))
    with pytest.raises(ValueError, match="excerpt"):
        driver2.execute(driver2.request_path, user2, s02, gateway=gateway2)
    assert gateway2.calls == []
    assert not (root2 / "formal-synthetic-rt").exists()
    user3, s03 = _approvals(root2, summary2["scope"], summary2["operator"], key2)
    placeholder_md = (f"[user](codex://threads/USER_THREAD_ID) · MSG · MSG\n\n"
                      f"scope {summary2['scope']} request {key2} "
                      f"operator {summary2['operator']}\n\n"
                      "批准 r7 单次尝试\n").encode()
    placeholder = json.loads(user3.read_bytes())
    placeholder["source"] = "USER_THREAD_ID"
    placeholder["statement_sha256"] = _sha(placeholder_md)
    user3.write_bytes(json.dumps(placeholder, sort_keys=True).encode())
    user3.with_suffix(".md").write_bytes(placeholder_md)
    with pytest.raises(ValueError, match="placeholder"):
        driver2.verify_approvals(user3, s03, driver2.request_path)
    assert gateway2.calls == []
