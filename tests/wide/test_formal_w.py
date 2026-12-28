"""Formal W joint launch: DeepSeek Explore joined to the registered W99 launch."""
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rsi_eda.wide.coverage import CoverageReport
from rsi_eda.wide.formal_w import launch_joint_formal
from rsi_eda.wide.run import _encode, _formal_inputs, inventory_of
from rsi_eda.wide.workers import TaskArchive

from .test_coverage import seal
from .test_explore import fixture
from .test_run import recording


def _approved_root(raw: Path) -> str:
    raw.mkdir()
    name = "formal-w-test"
    budget = "1" * 64
    manifest = seal(raw / "request.json", dict(
        run_id=raw.name, scope=name, attempts=1, retry=False, exclusive_output=str(raw),
        budget_sha256=budget, approved=False, operator="fixture", batch_id="b", explore={}))
    refs: dict[str, dict[str, Any]] = {}
    for role in ("user", "s0"):
        quote = f"offline fixture {role} has no authority"
        text = quote.encode()
        (raw / f"{role}.md").write_bytes(text)
        ref = dict(approved=True, request_sha256=manifest, scope=name, budget_sha256=budget,
                   decision="approve_execution", attempts=1, retries=0, role=role,
                   original_checked=True, operator="fixture", grant=quote, source=role,
                   statement_sha256=sha256(text).hexdigest())
        seal(raw / f"{role}.json", ref)
        refs[role] = ref
    seal(raw / "approvals.json", refs)
    return manifest


def test_formal_joint_launch_checks_the_registered_explore_request(tmp_path: Path) -> None:
    batch, _, _ = recording(tmp_path / "rec")
    raw = tmp_path / "isolated"
    manifest = _approved_root(raw)
    _, registry, audit = fixture(tmp_path / "ask.json")
    called: list[object] = []
    with pytest.raises(ValueError, match="unregistered Explore request"):
        launch_joint_formal(raw, manifest, batch.plan, registry, audit, None,  # type: ignore[arg-type]
                            called.append)
    assert not called


def _formal_receipts(tmp_path: Path, route_kind: str) -> tuple[str, ...]:
    """A completed joint root whose two task archives record the given route kind."""
    batch, _, _ = recording(tmp_path / "rec")
    raw = tmp_path / "isolated"
    raw.mkdir()
    name = "formal-w"
    budget = "1" * 64
    charge: dict[str, object] = {"run_id": raw.name, "input_digest": "d" * 64}
    explore: dict[str, object] = {
        "frozen": "f", "request": "r", "charge": charge,
        "events": [{"state": state, "request": charge}
                   for state in ("reserved", "charged", "started", "completed")],
    }
    explore_sha = seal(raw / "explore.json", explore)
    plan = replace(batch.plan, archive=explore_sha)
    template = json.loads(_encode({k: v for k, v in asdict(plan).items() if k != "archive"}))
    manifest = seal(raw / "request.json", dict(
        run_id=raw.name, scope=name, attempts=1, retry=False, exclusive_output=str(raw),
        budget_sha256=budget, approved=False, operator="fixture", batch_id=plan.policy.batch_id,
        explore={"frozen": "f", "request": "r", "digest": "d" * 64}, plan_template=template))
    refs: dict[str, dict[str, Any]] = {}
    for role in ("user", "s0"):
        quote = f"offline fixture {role} has no authority"
        text = quote.encode()
        (raw / f"{role}.md").write_bytes(text)
        ref: dict[str, Any] = dict(
            approved=True, request_sha256=manifest, scope=name, budget_sha256=budget,
            decision="approve_execution", attempts=1, retries=0, role=role,
            original_checked=True, operator="fixture", grant=quote, source=role,
            statement_sha256=sha256(text).hexdigest())
        seal(raw / f"{role}.json", ref)
        refs[role] = ref
    seal(raw / "approvals.json", refs)
    archives = []
    for i, (task_id, status) in enumerate((("w-000001", "SIMULATED_PASS"), ("w-000002", "REJECTED"))):
        path = raw / f"archive-{i}.json"
        digest = seal(path, dict(task_id=task_id, status=status, mode="wide", accepted=False,
                                 verdict={"reason": "new_location"}, manifest=manifest,
                                 route_kind=route_kind, online_calls=1))
        archives.append(TaskArchive(task_id, status, path, digest))
    seal(raw / "completion.json", {
        "finished": [t.task_id for t in archives],
        "seals": [{"task": t.task_id, "digest": t.digest} for t in archives]})
    seal(raw / "audit.json", {"manifest": manifest, "ok": True, "audit_complete": True,
                              "accepted": False})
    report = SimpleNamespace(tasks=tuple(SimpleNamespace(task_id=t.task_id, archive=t)
                                         for t in archives))
    return _formal_inputs(raw, manifest, plan, inventory_of(raw), cast(CoverageReport, report))


@pytest.mark.parametrize("route_kind", ["local-model", "deepseek-flash"])
def test_formal_inputs_accept_the_registered_route_kinds(tmp_path: Path, route_kind: str) -> None:
    assert _formal_receipts(tmp_path, route_kind) == ("w-000001", "w-000002")


def test_formal_inputs_reject_an_unknown_route_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing joint physical receipts"):
        _formal_receipts(tmp_path, "other-model")


def test_admit_formal_slots_admits_mechanism_then_transfer(tmp_path: Path) -> None:
    from rsi_eda.runtime.budget import Ledger
    from rsi_eda.wide.admission import admit_slot
    from rsi_eda.wide.formal_w import admit_formal_slots

    from .test_admission import cases

    plan, first, second = cases(tmp_path)
    ledger = Ledger("batch", {"drc": 5}, seconds=30)
    start, revised = admit_formal_slots(plan, first, second, ledger)
    assert start.result.status == "ADMITTED" and start.ready
    assert revised.result.status == "ADMITTED" and revised.ready
    assert ledger.balance("drc").charged == 5
    with pytest.raises(ValueError, match="wrong task order or frozen plan"):
        admit_slot(second, (), plan, Ledger("batch", {"drc": 5}, seconds=30))


def test_formal_wide_approvals_match_the_visible_requests(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.wide.formal_w import formal_wide_approvals

    from .test_workers import flash_pair

    plan, traces, actor = flash_pair(tmp_path / "pair", monkeypatch)
    approvals = formal_wide_approvals(plan, traces, actor, "f" * 64)
    assert [task for task, _ in approvals] == [t.slot.pick.seed.task_id for t in traces]
    old = dict(actor.approvals)
    for task, approval in approvals:
        assert approval.manifest == approval.user == approval.s0 == "f" * 64
        assert approval.request_digest == old[task].request_digest
    with pytest.raises(ValueError, match="manifest"):
        formal_wide_approvals(plan, traces, actor, "not-a-digest")


def test_dispatch_formal_wide_requires_exact_approvals(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.wide.formal_w import dispatch_formal_wide, formal_wide_approvals

    from .test_workers import flash_pair

    plan, traces, actor = flash_pair(tmp_path / "pair", monkeypatch)
    approvals = formal_wide_approvals(plan, traces, actor, "f" * 64)
    with pytest.raises(ValueError, match="approval"):
        dispatch_formal_wide(plan, traces, replace(actor, approvals=()), approvals[:1], 2)


def test_dispatch_formal_wide_runs_deepseek_with_the_approvals(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock

    from rsi_eda.wide.formal_w import dispatch_formal_wide, formal_wide_approvals

    from .test_workers import flash_pair

    plan, traces, actor = flash_pair(tmp_path / "pair", monkeypatch)
    approvals = formal_wide_approvals(plan, traces, actor, "f" * 64)
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)

    def connect(host: str, *, timeout: float) -> MagicMock:
        assert host == "api.deepseek.com"
        conn = MagicMock()

        def respond() -> MagicMock:
            body = json.loads(conn.request.call_args.args[2])
            response = MagicMock(status=200)
            response.read.return_value = json.dumps({
                "model": body["model"],
                "usage": dict(prompt_tokens=40, completion_tokens=8, total_tokens=48),
                "choices": [{"message": {"role": "assistant",
                                         "content": '{"stop":"missing edge evidence"}'},
                             "finish_reason": "stop"}],
            }).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    wire.side_effect = connect
    results = dispatch_formal_wide(plan, traces, replace(actor, approvals=()), approvals, 2)
    assert [r.status for r in results] == ["STOPPED", "STOPPED"]
    assert wire.call_count == 2


def test_close_formal_wide_pins_and_restores_the_written_index(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rsi_eda.wide.formal_w as fw
    from rsi_eda.wide.prefix import Prefix

    out = tmp_path / "out"
    raw = b"{}"
    digest = sha256(raw).hexdigest()

    def close(plan: object, root: object, inventory: object, output: Path, *,
              manifest: str) -> object:
        assert inventory == {"inv": "1"} and manifest == "9" * 64
        output.mkdir(parents=True, exist_ok=True)
        (output / "prefix.json").write_bytes(raw)
        (output / "index.json").write_bytes(b"index")
        return SimpleNamespace(prefix=Prefix(output / "prefix.json", digest, raw))

    seen: dict[str, str] = {}

    def restore(index: Path, pin: str) -> Prefix:
        seen.update(index=str(index), pin=pin)
        return Prefix(index.parent / "prefix.json", digest, raw)

    monkeypatch.setattr(fw, "close_physical", close)
    monkeypatch.setattr(fw, "inventory_of", lambda root: {"inv": "1"})
    monkeypatch.setattr(fw, "restore_joint", restore)
    prefix = fw.close_formal_wide(cast(Any, None), tmp_path, "9" * 64, out)
    assert prefix.digest == digest and seen["pin"] == sha256(b"index").hexdigest()
    assert seen["index"] == str(out / "index.json")

    monkeypatch.setattr(fw, "restore_joint",
                        lambda index, pin: Prefix(index.parent / "prefix.json", "0" * 64, raw))
    with pytest.raises(ValueError, match="restored prefix"):
        fw.close_formal_wide(cast(Any, None), tmp_path, "9" * 64, out)
