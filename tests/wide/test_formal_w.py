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
    from rsi_eda.wide.admission import admit_slot
    from rsi_eda.wide.formal_w import admit_formal_slots
    from rsi_eda.wide.workers import WorkerAccounts, reserve_workers

    from .test_admission import cases

    base, a, b = cases(tmp_path)
    plan = reserve_workers(base, previews=2)
    accounts = WorkerAccounts(plan, seconds=30, api_timeout=5)
    first = replace(a, pick=plan.selected[0])
    second = replace(b, pick=plan.selected[1])
    start, revised = admit_formal_slots(plan, first, second, accounts)
    assert start.result.status == "ADMITTED" and start.ready
    assert revised.result.status == "ADMITTED" and revised.ready
    assert [s.result.status for s in revised.steps] == ["REJECTED", "ADMITTED"]
    assert start.ready.env.ledger is accounts.tasks[0]
    assert revised.ready.env.ledger is accounts.tasks[1]
    assert accounts.group.balance("drc").charged == 5
    with pytest.raises(ValueError, match="wrong task order or frozen plan"):
        admit_slot(second, (), plan, accounts.tasks[1])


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


def test_dispatch_formal_joint_chains_admission_worker_close_and_restore(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rsi_eda.wide.formal_w as fw
    from rsi_eda.wide.prefix import Prefix

    calls: list[Any] = []
    prefix = Prefix(tmp_path / "out" / "prefix.json", "a" * 64, b"{}")

    def admit(plan: object, first: object, second: object,
              accounts: object) -> tuple[str, str]:
        calls.append(("admit", plan, first, second, accounts))
        return "trace-1", "trace-2"

    def approvals(plan: object, traces: object, actor: object,
                  manifest: str) -> tuple[str, ...]:
        calls.append(("approvals", plan, traces, actor, manifest))
        return ("approval",)

    def dispatch(plan: object, traces: object, actor: object, appr: object,
                 workers: int) -> tuple[TaskArchive, ...]:
        calls.append(("dispatch", plan, traces, actor, appr, workers))
        return cast(tuple[TaskArchive, ...], ("archive-1",))

    def completed(archives: tuple[TaskArchive, ...]) -> None:
        calls.append(("completed", archives))

    def close(plan: object, root: Path, manifest: str, output: Path) -> Prefix:
        calls.append(("close", plan, root, manifest, output))
        return prefix

    monkeypatch.setattr(fw, "admit_formal_slots", admit)
    monkeypatch.setattr(fw, "formal_wide_approvals", approvals)
    monkeypatch.setattr(fw, "dispatch_formal_wide", dispatch)
    monkeypatch.setattr(fw, "close_formal_wide", close)
    actor = SimpleNamespace(accounts="accounts")
    result = fw.dispatch_formal_joint(
        cast(Any, "plan"), cast(Any, "first"), cast(Any, "second"), cast(Any, actor),
        tmp_path, "9" * 64, tmp_path / "out", workers=3, completed=completed)
    assert result == prefix
    assert calls == [
        ("admit", "plan", "first", "second", "accounts"),
        ("approvals", "plan", ("trace-1", "trace-2"), actor, "9" * 64),
        ("dispatch", "plan", ("trace-1", "trace-2"), actor, ("approval",), 3),
        ("completed", ("archive-1",)),
        ("close", "plan", tmp_path, "9" * 64, tmp_path / "out"),
    ]

    def refuse(*args: object) -> tuple[str, str]:
        calls.append(("refuse",))
        raise ValueError("rejected admission")

    calls.clear()
    monkeypatch.setattr(fw, "admit_formal_slots", refuse)
    with pytest.raises(ValueError, match="rejected admission"):
        fw.dispatch_formal_joint(
            cast(Any, "plan"), cast(Any, "first"), cast(Any, "second"), cast(Any, actor),
            tmp_path, "9" * 64, tmp_path / "out")
    assert calls == [("refuse",)]


def _w4_transfer_slot(slot: Any, first: Any) -> Any:
    """The transfer hierarchy shape the formal W contract expects (remote block copies)."""
    from rsi_eda.wide.catalog import register_template
    from rsi_eda.wide.transfer import Binding as TransferBinding
    from rsi_eda.wide.transfer import Copy

    binding = slot.binding
    assert isinstance(binding, TransferBinding)
    material = replace(binding.material, copies=(
        Copy("VIA_dev", 1, False, 40, 0), Copy("VIA_dev", 0, True, 90, 40),
        Copy("STD", 0, False, 96, 7), Copy("STD", 0, False, 102, 17)))
    spec = replace(binding.template.spec, roles=binding.template.spec.roles + ("i0004_block",))
    source = replace(binding.template.source, material_digest=material.digest)
    policy = replace(binding.permissions, development=(source,))
    template = register_template(spec, source, policy)
    binding.registry.sources = (first.binding.template.source, source)
    return replace(slot, binding=replace(binding, material=material, template=template,
                                         permissions=policy))


def test_dispatch_formal_joint_offline_full_chain_with_real_close_and_restore(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock

    import rsi_eda.wide.formal_w as fw
    from rsi_eda.actor.model_service import DeepSeekRoute
    from rsi_eda.memory.binding import BindingRequest
    from rsi_eda.memory.genesis import initialize
    from rsi_eda.memory.objects import ObjectStore
    from rsi_eda.memory.revision import FactRegistry
    from rsi_eda.memory.snapshot import SnapshotRef
    from rsi_eda.wide.run import _encode, restore_joint
    from rsi_eda.wide.workers import DeepSeekActor, WorkerAccounts, reserve_workers

    from .test_admission import cases

    root = tmp_path / "root"
    root.mkdir()
    base, a, b = cases(tmp_path)
    b = _w4_transfer_slot(b, a)
    facts = FactRegistry({}, frozenset({a.binding.rule.digest}))
    memory = root / "memory"
    library = initialize(memory, "runtime-publisher", facts)
    snapshot = SnapshotRef(library.snapshot_id, library.snapshot_sha256)
    request = BindingRequest("repair", facts, snapshot_ref=snapshot,
                             expected_commit=library.genesis_commit_id)
    assert request.snapshot_ref and request.expected_commit
    base = replace(base, previous=replace(base.previous, commit=request.expected_commit,
                                          snapshot_digest=request.snapshot_ref.sha256))
    plan = reserve_workers(base, previews=2)
    charge = {"run_id": root.name, "input_digest": "e" * 64}
    explore = {"frozen": {"f": "x"}, "request": {"r": "y"}, "charge": charge,
               "events": [{"state": s, "request": charge}
                          for s in ("reserved", "charged", "started", "completed")],
               "usage": {"prompt_tokens": 0}}
    explore_bytes = _encode(explore)
    explore_sha = sha256(explore_bytes).hexdigest()
    (root / "explore.json").write_bytes(explore_bytes)
    plan = replace(plan, archive=explore_sha)
    (root / "plan.json").write_bytes(_encode(asdict(plan)))
    template = json.loads(_encode({k: v for k, v in asdict(plan).items() if k != "archive"}))
    proposal = dict(run_id=root.name, scope="g08-e2-test", attempts=1, retry=False,
                    exclusive_output=str(root), budget_sha256="1" * 64, approved=False,
                    operator="fixture", batch_id=plan.policy.batch_id,
                    explore=dict(frozen=explore["frozen"], request=explore["request"],
                                 digest=charge["input_digest"]),
                    plan_template=template)
    request_bytes = _encode(proposal)
    (root / "request.json").write_bytes(request_bytes)
    manifest = sha256(request_bytes).hexdigest()
    refs: dict[str, dict[str, Any]] = {}
    for role in ("user", "s0"):
        quote = f"offline fixture {role} has no authority"
        text = quote.encode()
        (root / f"{role}.md").write_bytes(text)
        ref: dict[str, Any] = dict(
            approved=True, request_sha256=manifest, scope="g08-e2-test",
            budget_sha256="1" * 64, decision="approve_execution", attempts=1,
            retries=0, role=role, original_checked=True, operator="fixture",
            grant=quote, source=role, statement_sha256=sha256(text).hexdigest())
        (root / f"{role}.json").write_bytes(_encode(ref))
        refs[role] = ref
    (root / "approvals.json").write_bytes(_encode(refs))
    (root / "audit.json").write_bytes(_encode({"manifest": manifest, "ok": True,
                                               "audit_complete": True, "accepted": False}))

    def rebind(slot: Any, side: str) -> Any:
        binding = replace(slot.binding, out=root / side,
                          charge=replace(slot.binding.charge, run_id=root.name))
        return replace(slot, binding=binding)

    a, b = rebind(replace(a, pick=plan.selected[0]), "first"), \
        rebind(replace(b, pick=plan.selected[1]), "second")
    accounts = WorkerAccounts(plan, seconds=30, api_timeout=5)
    actor = DeepSeekActor(request, ObjectStore(memory), accounts, DeepSeekRoute(512), (),
                          secret="synthetic-actor-only")
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)

    def reply(visible: dict[str, Any]) -> dict[str, Any]:
        editable = next(item for item in visible["objects"] if item["actions"])
        role, actions = editable["role"], editable["actions"]
        kind = "translate_x" if "translate_x" in actions else "move_left"
        return {"program": f"edit({role!r}, {kind!r}, 3)\nverify()",
                "edit": {"target": visible["targets"][0],
                         "checkpoint": "measured spacing gap in DBU",
                         "parameters": {f"{role}.delta": "gap in DBU from visible target"},
                         "expected": "increase spacing", "recheck": ["spacing"]},
                "references": [], "submit": True}

    def connect(host: str, *, timeout: float) -> MagicMock:
        assert host == "api.deepseek.com"
        conn = MagicMock()

        def respond() -> MagicMock:
            body = json.loads(conn.request.call_args.args[2])
            content = json.dumps(reply(json.loads(body["messages"][1]["content"])))
            response = MagicMock(status=200)
            response.read.return_value = json.dumps({
                "model": body["model"],
                "usage": dict(prompt_tokens=40, completion_tokens=8, total_tokens=48),
                "choices": [{"message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
            }).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    wire.side_effect = connect
    output = tmp_path / "W"
    seen: list[tuple[str, ...]] = []

    def completed(archives: tuple[TaskArchive, ...]) -> None:
        seen.append(tuple(archive.status for archive in archives))
        (root / "completion.json").write_bytes(_encode({
            "finished": [archive.task_id for archive in archives],
            "seals": [{"task": archive.task_id, "digest": archive.digest}
                      for archive in archives],
        }))

    prefix = fw.dispatch_formal_joint(plan, a, b, actor, root, manifest, output,
                                      completed=completed)
    assert seen == [("SIMULATED_PASS", "REJECTED")]
    assert wire.call_count == 2
    index = prefix.ref.parent / "index.json"
    assert restore_joint(index, sha256(index.read_bytes()).hexdigest()) == prefix
    record = json.loads((output / "index.json").read_bytes())
    assert record["finished"] == [p.seed.task_id for p in plan.selected]
    assert record["prefix"] == str(prefix.ref) and record["manifest"] == manifest
    archives = [json.loads(path.read_bytes())
                for path in sorted(root.rglob("worker/archive.json"))]
    assert [row["route_kind"] for row in archives] == ["deepseek-flash"] * 2
    assert accounts.group.balance("api").charged == 2
