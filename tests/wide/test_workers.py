"""Local recordings only. No model, live route, official deck or delivery."""
import json
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier
from collections.abc import Callable

import pytest

from rsi_eda.actor.model_service import LocalRoute
from rsi_eda.actor.session import Answer, Request
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.memory.binding import Binding, BindingRequest
from rsi_eda.memory.genesis import initialize
from rsi_eda.memory.match import Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.retrieval import Retrieval
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.snapshot import SnapshotRef
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide import mechanism, transfer, workers
from rsi_eda.wide.admission import AdmissionTrace, Slot, admit_slot
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.mechanism import Baseline
from rsi_eda.wide.mechanism_backend import Parent as AdmittedParent
from rsi_eda.wide.signature import Feature, Scene
from rsi_eda.wide.workers import (
    IsolatedRecords, RecordedActor, RecordedService, WorkerAccounts, reserve_workers, run_admitted,
)

from .test_admission import cases


def batch(root: Path, *, block_second: bool = False, remote: bool = False, api: int = 1, text: bool = False, subinterval: bool = False) -> tuple[
    BatchPlan, tuple[AdmissionTrace, AdmissionTrace], RecordedActor,
]:
    plan, a, b = cases(root)
    if subinterval:
        goal = a.binding.goal
        assert goal.interval
        a = replace(a, binding=replace(a.binding, goal=replace(goal, interval=replace(goal.interval, lo=1))))
    if remote:
        b = remote_slot(a, b)
    if api != 1:
        from rsi_eda.wide.allocation import plan_batch
        from rsi_eda.wide.explore import CellProposals

        demands = tuple(replace(d, cost=replace(d.cost, api=api)) for d in plan.policy.demands)
        policy_with_api = replace(plan.policy, demands=demands)
        cells = CellProposals(tuple(d.cell for d in demands), (), plan.archive)
        plan = plan_batch(plan.previous, cells, policy_with_api, plan.remaining)
        a = replace(a, pick=plan.selected[0])
        b = replace(b, pick=plan.selected[1])
    facts = FactRegistry({}, frozenset({a.binding.rule.digest}))
    memory = root / "memory"
    library = initialize(memory, "runtime-publisher", facts)
    snapshot = SnapshotRef(library.snapshot_id, library.snapshot_sha256)
    request = BindingRequest("repair", facts, snapshot_ref=snapshot, expected_commit=library.genesis_commit_id)
    if text:
        request = with_text(ObjectStore(memory), library.genesis_commit_id, a.binding.rule.digest)
    assert request.snapshot_ref and request.expected_commit
    plan = replace(plan, previous=replace(plan.previous, commit=request.expected_commit,
                                         snapshot_digest=request.snapshot_ref.sha256))
    group = Ledger("batch", {"api": 2, "program": 2, "drc": 7, "measure": 4}, seconds=30)

    def task(name: str, drc: int) -> Ledger:
        return Ledger(name, {"api": 1, "program": 1, "drc": drc, "measure": 2},
                      parent=group, seconds=30, api_timeout=5)

    first = admit_slot(a, (), plan, task("one", 3))
    second = admit_slot(b, (first,), plan, task("two", 0 if block_second else 4))
    assert first.ready and bool(second.ready) != block_second
    responses = tuple((p.seed.task_id, Answer(raw='{"stop":"end of recording"}',
                                              usage={"tokens": 7})) for p in plan.selected)
    return plan, (first, second), RecordedActor(request, ObjectStore(memory), responses)


def test_wide_session_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, traces, actor = batch(tmp_path)
    gate = Barrier(2, timeout=3)
    calls: list[tuple[RecordedService, Request]] = []
    start = RecordedService.start

    def overlapping(service: RecordedService, request: Request,
                    timeout: float | None) -> Callable[[], Answer]:
        calls.append((service, request))
        gate.wait()
        if "i0001_pad" in request.messages[-1].content:
            raise RuntimeError("controlled task failure")
        return start(service, request, timeout)

    with monkeypatch.context() as patch:
        patch.setattr(RecordedService, "start", overlapping)
        archives = run_admitted(plan, traces, actor, workers=2)
    assert len(calls) == 2 and calls[0][0] is not calls[1][0]
    assert [a.task_id for a in archives] == ["w-000001", "w-000002"]
    assert [a.status for a in archives] == ["STOPPED", "UNVERIFIED"]
    assert archives[0].path.parent != archives[1].path.parent
    for i, archive in enumerate(archives):
        saved = json.loads(archive.path.read_bytes())
        assert saved["snapshot"] == plan.previous.snapshot_digest
        assert saved["query"]["status"] == "miss" and saved["query"]["queries_used"] == 1
        messages = saved["decision"]["request"]["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        shown = messages[-1]["content"]
        assert archive.task_id in shown and archives[1-i].task_id not in shown
        sent, = [request for _, request in calls if request.messages[-1].content == shown]
        assert sent.digest == saved["decision"]["request"]["digest"]
        guidance = json.loads(shown)["guidance"]
        assert guidance["status"] == "miss" and guidance["miss_reason"] == "no_visible_match"
        assert guidance["follow_up"][0] == "diagnose locally without experience"
        assert "visible target" in guidance["follow_up"][1] and "stop" in guidance["follow_up"][1]
        assert all(not guidance[k] for k in ("suggestions", "pending", "reminders"))
        assert ("i0001_pad" in shown) == bool(i)
        assert not any(s in shown for s in ("baseline", "reference", "patch", "answer", "seed",
                                             "previous_failure", str(tmp_path)))
        for trace in traces:
            assert trace.ready and trace.ready.sample.baseline.gds_sha256 not in shown
        assert saved["spent"]["api"] == 1 and saved["online_calls"] == 0
        assert all(e["request"]["task_id"] == archive.task_id for e in saved["events"])

    plan, traces, actor = batch(tmp_path / "blocked", block_second=True)
    result = run_admitted(plan, traces, actor, workers=2)
    assert [a.status for a in result] == ["STOPPED", "NOT_ADMITTED"]
    refused = json.loads(result[1].path.read_bytes())
    assert refused["decision"] is None and refused["spent"]["api"] == 0


def recorded_edit(
    trace: AdmissionTrace, role: str, kind: str, delta: int, *,
    checkpoint: str = "gap on the parent marker",
    adjustment: str = "LOCAL.S.1 spacing adjustment in DBU",
    expected: str = "increase local separation",
) -> tuple[str, Answer]:
    assert trace.ready
    target = trace.ready.parent.policy.targets[0]
    edit = {
        "target": f"{target.rule}@{target.key}", "checkpoint": checkpoint,
        "parameters": {role + ".delta": adjustment},
        "expected": expected, "recheck": ["spacing", "remote placements"],
    }
    source = f"edit({role!r}, {kind!r}, {delta})\nverify()"
    return trace.slot.pick.seed.task_id, Answer(raw=json.dumps({
        "program": source, "edit": edit, "references": [], "submit": True,
    }, separators=(",", ":")), usage={"tokens": 19})


def test_wide_no_commit(tmp_path: Path) -> None:
    from hashlib import sha256

    plan, traces, actor = batch(tmp_path, remote=True)
    actor = replace(actor, responses=(
        recorded_edit(traces[0], "right", "translate_x", 5),
        recorded_edit(traces[1], "i0001_pad", "move_right", 4),
    ))
    originals = []
    for trace in traces:
        assert trace.ready
        parent = trace.ready.parent.report
        originals.append((parent.gds.read_bytes(), parent.report.read_bytes()))
    results = run_admitted(plan, traces, actor, workers=2)
    assert [a.status for a in results] == ["SIMULATED_PASS", "REJECTED"]
    for i, archive in enumerate(results):
        initial = traces[i].ready
        assert initial
        parent = initial.parent.report
        assert (parent.gds.read_bytes(), parent.report.read_bytes()) == originals[i]
        assert sha256(archive.path.read_bytes()).hexdigest() == archive.digest
        saved = json.loads(archive.path.read_bytes())
        assert saved["submission"] == "SIMULATED" and saved["accepted"] is False
        assert saved["decision"]["decision"]["submit"] is True
        visible = json.loads(saved["decision"]["request"]["messages"][1]["content"])
        assert visible["guidance"]["miss_reason"] == "no_visible_match"
        assert visible["guidance"]["follow_up"][0] == "diagnose locally without experience"
        assert saved["query"]["queries_used"] == 1 and saved["query"]["budget_left"] == 0
        assert saved["decision"]["usage"] == {"tokens": 19} and saved["online_calls"] == 0
        assert saved["verification"]["parent_gds_sha256"] == parent.gds_sha256
        assert saved["verification"]["hard_status"] == "PASSED"
        assert saved["spent"] == {"api": 1, "program": 1, "drc": 3+i, "measure": 1-i,
                                  "sanity": 0, "preview": 0}
        assert saved["candidate"]["charge"]["task_id"] == archive.task_id
        assert saved["candidate"]["charge"]["revision"] == i
        assert saved["candidate"]["gds_sha256"] == sha256(Path(saved["candidate"]["gds"]).read_bytes()).hexdigest()
        assert saved["candidate"]["gds_sha256"] != parent.gds_sha256
        assert saved["candidate"]["report_sha256"] == sha256(Path(saved["candidate"]["report"]).read_bytes()).hexdigest()
        assert all(e["request"]["task_id"] == archive.task_id for e in saved["events"])
        verdict = saved["verdict"]
        if i:
            assert verdict["reason"] == "new_location" and verdict["added"] == 1
            assert verdict["retained"] == 1 and verdict["decision"] == "REJECTED"
        else:
            assert verdict["decision"] == "ADVANCE" and verdict["task_complete"]
            assert verdict["removed"] == 1 and verdict["added"] == 0


def test_explicit_snapshot_and_ledger_only(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path)
    request = actor.request
    assert request.snapshot_ref
    for wrong in (
        replace(request, mode="acceptance"), replace(request, snapshot_ref=None),
        replace(request, snapshot_ref=replace(request.snapshot_ref, snapshot_id="8"*64)),
        replace(request, expected_commit="d"*64), replace(request, allow_empty_fallback=True),
        replace(request, retrieval_strategy="future"), replace(request, view_id="subset"),
    ):
        with pytest.raises(ValueError, match="snapshot"):
            run_admitted(plan, traces, replace(actor, request=wrong), 2)
    with pytest.raises(ValueError, match="plan"):
        run_admitted(plan, traces, actor, 3)
    first, second = traces
    assert first.ready and second.ready
    swapped = replace(first.ready, env=replace(first.ready.env, ledger=Ledger("other", {"api": 1})))
    with pytest.raises(ValueError, match="ledger"):
        run_admitted(plan, (replace(first, ready=swapped), second), actor, 1)
    assert not any((t.slot.binding.out / "worker").exists() for t in traces)
    assert first.ready.env.ledger.balance("api").charged == 0


def test_private_output_conflict_preserves_sibling(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path)
    taken = traces[1].slot.binding.out / "worker"
    taken.mkdir()
    original = taken / "archive.json"
    original.write_bytes(b"existing evidence")
    results = run_admitted(plan, traces, actor, 2)
    assert results[0].status == "STOPPED" and results[0].path.is_file()
    assert results[1].status == "UNVERIFIED"
    assert results[1].path != original and original.read_bytes() == b"existing evidence"
    assert json.loads(results[1].path.read_bytes())["spent"]["api"] == 0


def test_reserved_api_before_actor(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path, api=0)
    results = run_admitted(plan, traces, actor, workers=1)
    assert [r.status for r in results] == ["UNVERIFIED", "UNVERIFIED"]
    for row in results:
        saved = json.loads(row.path.read_bytes())
        assert saved["spent"]["api"] == 0 and saved["decision"] is None
        assert "budget" in saved["error"]


def with_text(store: ObjectStore, parent: str, bundle: str) -> BindingRequest:
    """A local development fixture from the L23 test registry, before batch opening."""
    from hashlib import sha256
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from memory.test_binding import POLICY, PUBLISHER, _fact, _registry, _review, _revision
    else:
        from tests.memory.test_binding import POLICY, PUBLISHER, _fact, _registry, _review, _revision
    from rsi_eda.memory.commit import CommitRequest, commit_decision
    from rsi_eda.memory.g3 import review_claims
    from rsi_eda.memory.history import read_pointer
    from rsi_eda.memory.learn import Claim, Proposal
    from rsi_eda.memory.request import identify_request
    from rsi_eda.memory.revision import revision_to_bytes

    registry = replace(_registry(), rule_bundles=frozenset({bundle}))
    base = _revision("exp-000001", claim="Inspect the editable spacing contributor")
    revision = replace(base, match=replace(base.match, topology="via", rule_bundle=bundle))
    fact = replace(_fact("evidence-00001"), rule_bundle=bundle, interval=(0, 16))
    evidence = _review(fact)
    proposal = Proposal(admitted=True, operation="add", reason="fixture", task_id="task-001",
                        run_id="run-1", revision=1, scope="via", prohibitions=(), recheck=("gap",),
                        citations=("evidence-00001",),
                        claims=(Claim(text=base.guidance.claim, kind="positive", scope="via"),),
                        calls=1, budget=1, view_id="view-001")
    request = CommitRequest(
        identity=identify_request("event-1", proposal, parent, evidence), publisher=PUBLISHER,
        policy=POLICY, registry=registry, proposal=proposal, evidence=evidence, revision=revision,
        candidate_digest=sha256(revision_to_bytes(revision)).hexdigest(),
    )
    result = commit_decision(store, request, parent, review_claims(proposal, evidence, None))
    assert result.status == "PUBLISHED"
    pointer = read_pointer(store)
    return BindingRequest("repair", registry, snapshot_ref=SnapshotRef(pointer.snapshot_id, pointer.sha256),
                          expected_commit=pointer.commit_id)


def test_frozen_text_requires_parent_observation(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path, text=True)
    pointer = tmp_path / "memory/current.json"
    before = pointer.read_bytes()
    one, two = run_admitted(plan, traces, actor, 2)
    flat, cell = (json.loads(a.path.read_bytes()) for a in (one, two))
    assert flat["query"]["status"] == "hit"
    assert flat["observations"]["gap_dbu"] == 5
    assert flat["spent"]["measure"] == 1 and flat["query"]["budget_left"] == 0
    assert cell["query"]["status"] == "miss" and cell["query"]["rejections"]
    for row, visible in ((flat, True), (cell, False)):
        sent = row["decision"]["request"]["messages"][-1]["content"]
        assert ("Inspect the editable spacing contributor" in sent) == visible
        guidance = json.loads(sent)["guidance"]
        assert guidance["status"] == row["query"]["status"]
        if visible:
            assert "miss_reason" not in guidance and "follow_up" not in guidance
        else:
            assert guidance["miss_reason"] == "hard_filtered"
            assert guidance["follow_up"][0] == "diagnose locally without experience"
            assert "exp-000001" not in sent and "rejections" not in guidance
    assert pointer.read_bytes() == before


def test_worker_seals_evidence_and_refuses_nonliteral_program(tmp_path: Path) -> None:
    from hashlib import sha256

    plan, traces, actor = batch(tmp_path, remote=True)
    task, answer = recorded_edit(traces[0], "right", "translate_x", 5)
    content = json.loads(answer.raw)
    content["program"] = "edit('right', 'translate_x', 4+1)\nverify()"
    actor = replace(actor, responses=((task, Answer(raw=json.dumps(content))),
                                    recorded_edit(traces[1], "i0001_pad", "move_right", 4)))
    first, second = run_admitted(plan, traces, actor, 2)
    flat, cell = (json.loads(a.path.read_bytes()) for a in (first, second))
    assert first.status == "UNVERIFIED" and "literal" in flat["error"]
    assert flat["spent"]["drc"] == 2 and flat["spent"]["program"] == 1
    assert second.status == "REJECTED"
    for row in (flat, cell):
        assert row["mode"] == "wide" and row["binding_mode"] == "repair"
        assert row["parent"]["gds_sha256"] == row["query"]["target"]["parent_digest"]
        assert row["reserved"]["candidate"] == 1
        for path, digest in row["artifacts"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    assert {"verification.json", "projection.json", "admission-v1-t0.json"} <= {
        Path(p).name for p in cell["artifacts"]
    }
    assert cell["verdict"]["delta"]["added"][0]["count"] == 1


def test_lost_admission_does_not_cancel_sibling(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path)
    second = traces[1]
    identity = second.slot.binding.out / "admission-v1-t0.json"
    identity.rename(identity.with_suffix(".lost"))
    first, lost = run_admitted(plan, traces, actor, workers=2)
    assert first.status == "STOPPED" and first.path.is_file()
    assert lost.status == "UNSEALED" and not lost.digest and lost.error
    assert second.ready and second.ready.env.ledger.balance("api").charged == 0


def test_verification_alone_is_not_a_submission(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path)
    task, response = recorded_edit(traces[0], "right", "translate_x", 5)
    body = json.loads(response.raw)
    body.pop("submit")
    actor = replace(actor, responses=((task, Answer(raw=json.dumps(body))), actor.responses[1]))
    first, other = run_admitted(plan, traces, actor, 1)
    row = json.loads(first.path.read_bytes())
    assert first.status == "SIMULATED_PASS" and other.status == "STOPPED"
    assert row["verdict"]["decision"] == "ADVANCE" and row["accepted"] is False
    assert row["submission"] == "NOT_REQUESTED"


def test_optional_observation_preserves_mandatory_measurement_budget(tmp_path: Path) -> None:
    plan, traces, actor = batch(tmp_path, text=True, subinterval=True)
    actor = replace(actor, responses=(recorded_edit(traces[0], "right", "translate_x", 5),
                                      actor.responses[1]))
    one, two = run_admitted(plan, traces, actor, 2)
    row = json.loads(one.path.read_bytes())
    assert one.status == "SIMULATED_PASS" and two.status == "STOPPED"
    assert row["query"]["status"] == "miss" and not row["observations"]
    guidance = json.loads(row["decision"]["request"]["messages"][1]["content"])["guidance"]
    assert guidance["miss_reason"] == "pending_observation"
    assert guidance["pending"] == row["query"]["pending"] and guidance["pending"]
    assert "unknown" in guidance["follow_up"][0] and "re-query" not in str(guidance)
    assert row["spent"]["measure"] == 2
    measured = [e["request"]["event_id"] for e in row["events"]
                if e["state"] == "charged" and e["request"]["resource"] == "measure"]
    assert [m.split("/")[-1] for m in measured] == ["original", "global"]


def test_isolated_plan_and_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.wide import workers as runtime

    plan, _, _ = cases(tmp_path / "planning")
    assert len(runtime.reserve_workers(plan, previews=1).selected) == 1
    assert not runtime.reserve_workers(plan, previews=0).selected
    bound, traces, actor = worker_pair(tmp_path / "actual")
    assert bound.reserved == runtime.WorkerFunds(3, 2, 3, 2, 2, 2, 2, 2, 4)
    gate = Barrier(2, timeout=3)
    seen: list[Request] = []
    start = RecordedService.start

    def overlap(service: RecordedService, request: Request, timeout: float | None) -> Callable[[], Answer]:
        seen.append(request)
        gate.wait()
        if "w-000001" in request.messages[-1].content:
            raise OSError("controlled offline failure")
        return start(service, request, timeout)

    with monkeypatch.context() as patch:
        patch.setattr(RecordedService, "start", overlap)
        results = runtime.run_isolated_records(bound, traces, actor, workers=2)
    assert len(seen) == 2 and [r.status for r in results] == ["UNVERIFIED", "STOPPED"]
    assert [r.task_id for r in results] == ["w-000001", "w-000002"]
    for i, archive in enumerate(results):
        doc = json.loads(archive.path.read_bytes())
        assert doc["snapshot"] == bound.previous.snapshot_digest
        assert doc["route_kind"] == "isolated-recording" and doc["online_calls"] == 0
        assert doc["query"]["queries_used"] == 1 and doc["reserved"]["preview"] == 1
        assert doc["spent"]["preview"] == doc["spent"]["program"] == 0
        messages = doc["decision"]["request"]["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        shown = messages[-1]["content"]
        assert archive.task_id in shown and results[1-i].task_id not in shown
        assert all(term not in shown for term in ("baseline", "patch", "seed", str(tmp_path)))
        assert "translate_x" in messages[0]["content"] and "move_right" in messages[0]["content"]
        assert doc["session"]["digest"] == actor.route.frozen.digest
    assert actor.accounts.group.balance("api").charged == 2
    assert actor.accounts.group.balance("preview").charged == 0


def remote_slot(a: Slot, b: Slot) -> Slot:
    from rsi_eda.wide.catalog import register_template
    from rsi_eda.wide.transfer import Binding
    cell = b.binding
    assert isinstance(cell, Binding)
    copies = cell.material.copies
    material = replace(cell.material, copies=(*copies[:2], replace(copies[2], dx=90, dy=50)))
    source = replace(cell.template.source, material_digest=material.digest)
    policy = replace(cell.permissions, development=(source,))
    template = register_template(cell.template.spec, source, policy)
    cell.registry.sources = (a.binding.template.source, source)
    b = replace(b, binding=replace(cell, material=material, template=template, permissions=policy))
    return b


def worker_pair(root: Path, *, no_revision: bool = False, other_account: bool = False) -> tuple[BatchPlan, tuple[AdmissionTrace, ...], IsolatedRecords]:
    base, a, b = cases(root)
    b = remote_slot(a, b)
    facts = FactRegistry({}, frozenset({a.binding.rule.digest}))
    memory = root / "memory"
    library = initialize(memory, "runtime-publisher", facts)
    snapshot = SnapshotRef(library.snapshot_id, library.snapshot_sha256)
    request = BindingRequest("repair", facts, snapshot_ref=snapshot, expected_commit=library.genesis_commit_id)
    base = replace(base, previous=replace(base.previous, commit=library.genesis_commit_id,
                                          snapshot_digest=snapshot.sha256))
    if no_revision:
        base = replace(base, policy=replace(base.policy, max_revisions=0))
    plan = reserve_workers(base, previews=2)
    accounts = WorkerAccounts(plan, seconds=30, api_timeout=5)
    first = admit_slot(replace(a, pick=plan.selected[0]), (), plan, accounts.tasks[0])
    second_book = Ledger("other", {"drc": 4}) if other_account else accounts.tasks[1]
    second = admit_slot(replace(b, pick=plan.selected[1]), (first,), plan, second_book)
    route = LocalRoute("local-fixture", "a" * 64, "b" * 64, 18082, 512, 19)
    responses = tuple((t.slot.pick.seed.task_id, Answer(raw='{"stop":"done"}')) for t in (first, second))
    return plan, (first, second), IsolatedRecords(request, ObjectStore(memory), responses, accounts, route)


def test_local_worker_route_rejects_unapproved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval
    from rsi_eda.wide import workers as runtime

    stub = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", stub)
    plan, traces, actor = worker_pair(tmp_path / "blocked")
    live = runtime.LocalActor(actor.request, actor.store, actor.accounts, actor.route, ())
    with pytest.raises(ValueError, match="approval"):
        runtime.run_local(plan, traces, live, 2)
    assert not stub.called and actor.accounts.group.balance("api").charged == 0

    pilot, prep, recording = worker_pair(tmp_path / "prep")
    rows = runtime.run_isolated_records(pilot, prep, recording, 2)
    signed = tuple((r.task_id, Approval("f" * 64, "f" * 64, "f" * 64,
                    json.loads(r.path.read_bytes())["decision"]["request"]["digest"])) for r in rows)
    reply = stub.return_value.getresponse.return_value
    reply.status = 200
    reply.read.return_value = json.dumps({"model": actor.route.model, "choices": [
        {"message": {"content": '{"stop":"done"}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 41, "completion_tokens": 5, "total_tokens": 46}}).encode()
    results = runtime.run_local(plan, traces, replace(live, approvals=signed), 2)
    assert [r.status for r in results] == ["STOPPED", "STOPPED"]
    assert stub.return_value.request.call_count == 2
    posted = [json.loads(call.args[2])["messages"] for call in stub.return_value.request.call_args_list]
    assert len({json.loads(messages[-1]["content"])["task_id"] for messages in posted}) == 2
    for r in results:
        doc = json.loads(r.path.read_bytes())
        assert doc["online_calls"] == 1 and doc["route_kind"] == "local-model"
        assert doc["provider_reply"] == '{"stop":"done"}' and doc["decision"]["usage"]["total_tokens"] == 46
        assert doc["manifest"] == "f" * 64 and not doc["spent"]["program"]
        messages = doc["decision"]["request"]["messages"]
        assert messages in posted
        sent = json.loads(messages[-1]["content"])
        assert sent["task_id"] == r.task_id and sent["guidance"]["status"] == "miss"
        assert sent["guidance"]["follow_up"][0] == "diagnose locally without experience"
        assert doc["decision"]["decision"]["kind"] == "stop"
        assert "candidate" not in doc and "verdict" not in doc and not doc["accepted"]
        assert doc["spent"] == dict(api=1, program=0, preview=0, measure=0, sanity=0,
                                    drc=2 + int(r.task_id == "w-000002"))
        receipt = doc["transport"]
        assert receipt["stage"] == "complete" and receipt["http_status"] == 200
        assert receipt["started"] and receipt["usage_known"] and not receipt["timed_out"]
        assert 0 <= receipt["elapsed_seconds"] <= doc["decision"]["seconds"]


@pytest.fixture
def isolated_worker() -> None:
    from rsi_eda.actor.isolated_worker import worker_available
    if not worker_available():
        pytest.skip("external evidence requires the pinned local R08 worker")


@pytest.mark.usefixtures("isolated_worker")
def test_isolated_worker_no_commit(tmp_path: Path) -> None:
    from hashlib import sha256
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    assert [[s.revision for s in t.steps] for t in traces] == [[0], [0, 1]]
    assert traces[1].steps[0].result.reason.endswith("missing_marker")
    assert all(step.attempt_id == 0 for trace in traces for step in trace.steps)
    actor = replace(actor, responses=(
        recorded_edit(
            traces[0], "right", "translate_x", 5,
            checkpoint="left edge of right at x=17 faces right edge of left at x=12, "
                       "gap 5 DBU < LOCAL.S.1 minimum 8 DBU",
            adjustment="+5 DBU shifts the whole rectangle away, covering the 3 DBU deficit plus 2 DBU",
            expected="Gap grows to 10 DBU",
        ),
        recorded_edit(traces[1], "i0001_pad", "move_right", 4),
    ))
    current = tmp_path / "memory/current.json"
    frozen = {current: current.read_bytes()}
    for trace in traces:
        assert trace.ready
        base = trace.ready.parent.report
        for path in (base.gds, base.report):
            frozen[path] = path.read_bytes()
    results = run_isolated_records(plan, traces, actor, 2)
    rows = [json.loads(r.path.read_bytes()) for r in results]
    assert [r.status for r in results] == ["SIMULATED_PASS", "REJECTED"], [d.get("error") for d in rows]
    assert all(path.read_bytes() == content for path, content in frozen.items())
    assert rows[1]["verdict"]["reason"] == "new_location"
    basis = rows[0]["decision"]["decision"]["program"]["basis"]
    assert "left edge of right at x=17" in basis["checkpoint"] and "right edge of left at x=12" in basis["checkpoint"]
    assert "5 DBU < LOCAL.S.1 minimum 8 DBU" in basis["checkpoint"]
    assert "+5 DBU" in basis["parameters"]["right.delta"] and "10 DBU" in basis["expected"]
    remote = rows[1]["verdict"]["delta"]
    assert remote["retained"] == [dict(rows[1]["policy"]["targets"][0], count=1)]
    assert remote["added"] == [
        {"rule": "LOCAL.S.1", "key": "[((90, 44), (102, 44)), ((90, 50), (100, 50))]", "count": 1},
    ]
    changes = {c["object_id"]: c["new"] for c in rows[1]["preview"]["changes"]}
    assert changes["i0001_pad"]["x0"] == 17 and changes["i0002_pad"]["y1"] == 44
    assert len({d["isolation"]["worker_id"] for d in rows}) == 2
    for i, doc in enumerate(rows):
        assert sha256(results[i].path.read_bytes()).hexdigest() == results[i].digest
        assert doc["accepted"] is False and doc["submission"] == "SIMULATED"
        # The positive control must fit the same constrained wire shape as a live proposal.
        request = doc["decision"]["request"]
        shown = request["messages"][1]["content"]
        assert request["grammar"] == actor.route.request(shown).grammar
        assert json.loads(shown)["edge_index"]
        raw = doc["decision"]["response"]
        assert json.loads(raw).get("references") == []
        assert json.dumps(json.loads(raw), separators=(",", ":")) == raw
        assert doc["isolation"]["reaped"] and doc["isolation"]["uid"] == 65534
        assert doc["lock"]["worker_id"] == doc["isolation"]["worker_id"]
        assert doc["lock"]["draft"] == doc["preview"]["draft_digest"]
        assert doc["lock"]["binding"]["snapshot"] == plan.previous.snapshot_digest
        assert doc["lock"]["binding"]["revision"] == doc["steps"][-1]["revision"]
        assert doc["matched_geometry"] and doc["verification"]["hard_status"] == "PASSED"
        assert doc["spent"] == dict(api=1, program=1, preview=1, measure=1-i, drc=3+i, sanity=0)
        assert [e["tool"] for e in doc["program"]["exchanges"]] == ["edit", "verify"]
        assert doc["online_calls"] == 0 and doc["decision"]["usage"]["tokens"] == 19
        assert all(e["request"]["task_id"] == doc["task_id"] for e in doc["events"])
        assert all(sha256(Path(p).read_bytes()).hexdigest() == value for p, value in doc["artifacts"].items())
    assert actor.accounts.group.balance("preview").completed == 2
    assert actor.accounts.group.balance("drc").completed == 7


@pytest.mark.usefixtures("isolated_worker")
@pytest.mark.parametrize("dx", [-5, -8, -9])
def test_isolated_cut_coverage_loss_stops_before_drc(tmp_path: Path, dx: int) -> None:
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    actor = replace(actor, responses=(
        actor.responses[0], recorded_edit(traces[1], "i0001_pad", "move_right", dx),
    ))
    first, second = run_isolated_records(plan, traces, actor, 2)
    bad = json.loads(second.path.read_bytes())
    assert first.status == "STOPPED" and second.status == "UNVERIFIED"
    assert "protected_overlap" in bad["error"] and "candidate" not in bad
    assert bad["spent"] == dict(api=1, program=1, preview=1, measure=0, drc=3, sanity=0)
    assert not bad["accepted"] and actor.accounts.group.balance("drc").charged == 5


def test_isolated_accounts_are_not_inflated(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import WorkerFunds
    plan, traces, actor = worker_pair(tmp_path / "caps")
    assert isinstance(plan.reserved, WorkerFunds)
    for changed in (replace(plan.reserved, preview=3), replace(plan.reserved, measure=22),
                    replace(plan.reserved, program=0)):
        with pytest.raises(ValueError, match="reservation"):
            WorkerAccounts(replace(plan, reserved=changed), seconds=30, api_timeout=5)
    assert actor.accounts.tasks[0].balance("preview").limit == 1
    assert actor.accounts.group.balance("preview").limit == 2
    assert not actor.accounts.group.balance("api").charged


def test_failed_admission_keeps_real_ledger(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path / "rejected", no_revision=True)
    assert not traces[1].ready and traces[1].result.status == "REJECTED"
    first, second = run_isolated_records(plan, traces, actor, 2)
    assert first.status == "STOPPED" and second.status == "NOT_ADMITTED"
    doc = json.loads(second.path.read_bytes())
    events = actor.accounts.tasks[1].events
    assert [e["state"] for e in doc["events"]] == [e.state for e in events]
    assert doc["spent"]["drc"] == 2 and len(events) == 8
    assert doc["spent"]["api"] == 0 and not doc["decision"]
    assert actor.accounts.group.balance("drc").charged == 4
    wrong, bad, holder = worker_pair(tmp_path / "wrong", no_revision=True, other_account=True)
    with pytest.raises(ValueError, match="ledger"):
        run_isolated_records(wrong, bad, holder, 2)
    assert holder.accounts.group.balance("api").charged == 0


@pytest.mark.usefixtures("isolated_worker")
def test_isolated_invalid_arguments_still_seal(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    task, response = recorded_edit(traces[0], "right", "translate_x", 5)
    raw = json.loads(response.raw)
    raw["program"] = "edit('right','translate_x',{1:2,'a':3,(1,):4})\nverify()"
    actor = replace(actor, responses=((task, replace(response, raw=json.dumps(raw))), actor.responses[1]))
    first, second = run_isolated_records(plan, traces, actor, 2)
    assert first.status == "UNVERIFIED" and second.status == "STOPPED", first
    doc = json.loads(first.path.read_bytes())
    assert doc["program"]["outcome"] == "REFUSED" and doc["isolation"]["reaped"]
    assert doc["spent"]["program"] == 1 and not doc["spent"]["preview"] and "candidate" not in doc
    assert doc["program"]["exchanges"][0]["arguments"][2] == [
        "dict", [[1, 2], ["a", 3], [["tuple", [1]], 4]],
    ]


@pytest.mark.usefixtures("isolated_worker")
def test_local_mixed_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two in-memory HTTP doubles. Only the first produces an isolated candidate."""
    import http.client
    from unittest.mock import MagicMock
    from rsi_eda.actor.model_service import Approval
    from rsi_eda.wide import workers as runtime

    pilot, prep, recording = worker_pair(tmp_path / "inputs")
    frozen = runtime.run_isolated_records(pilot, prep, recording, 2)
    signed = tuple((r.task_id, Approval("e" * 64, "e" * 64, "e" * 64,
                    json.loads(r.path.read_bytes())["decision"]["request"]["digest"])) for r in frozen)
    plan, traces, actor = worker_pair(tmp_path / "mixed")
    token = "fixture-no-leak"
    live = runtime.LocalActor(actor.request, actor.store, actor.accounts, actor.route, signed, token)
    _, answer = recorded_edit(traces[0], "right", "translate_x", 5)
    barrier = Barrier(2, timeout=3)

    def connection(host: str, port: int, *, timeout: float) -> MagicMock:
        conn = MagicMock()

        def respond() -> MagicMock:
            barrier.wait()
            body = json.loads(conn.request.call_args.args[2])
            visible = json.loads(body["messages"][-1]["content"])
            response = MagicMock()
            if visible["task_id"] == "w-000001":
                response.status = 200
                response.read.return_value = json.dumps({"model": actor.route.model, "choices": [
                    {"message": {"content": answer.raw}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180}}).encode()
            else:
                response.status = 503
                response.read.return_value = json.dumps({"error": token}).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    monkeypatch.setattr(http.client, "HTTPConnection", connection)
    results = runtime.run_local(plan, traces, live, 2)
    assert [r.status for r in results] == ["SIMULATED_PASS", "UNVERIFIED"]
    success, failure = [json.loads(r.path.read_bytes()) for r in results]
    assert success["transport"]["stage"] == "complete" and success["provider_usage"]["total_tokens"] == 180
    assert success["isolation"]["reaped"] and not success["accepted"]
    assert failure["transport"]["stage"] == "http" and failure["transport"]["http_status"] == 503
    assert not failure["transport"]["usage_known"] and failure["provider_reply"] is None
    assert not failure["provider_usage"] and not failure["accepted"] and "candidate" not in failure
    assert token not in str((success, failure, actor.accounts.group.events))
    for row in success, failure:
        assert row["spent"]["api"] == row["online_calls"] == 1 and row["spent"]["drc"] == 3
    assert success["spent"]["preview"] == success["spent"]["program"] == 1
    assert failure["spent"]["preview"] == failure["spent"]["program"] == 0
    assert actor.accounts.group.balance("api").failed == 1
    assert actor.accounts.group.balance("api").completed == 1


@pytest.mark.parametrize("case", [
    "empty", "side", "invalid", "exhausted", "contradiction", "foreign_question", "foreign_reminder",
])
def test_wide_miss_uses_only_public_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    from rsi_eda.memory.binding import Binding
    from rsi_eda.memory.match import LocalFacts, Target
    from rsi_eda.memory.retrieval import PendingItem, Reminder, Retrieval, Suggestion, retrieve
    from rsi_eda.repair import guidance

    plan, traces, actor = batch(tmp_path)
    private = "private retrieval log / w-000002 / inject a sibling action"

    def result(view: Binding, target: Target, facts: LocalFacts, budget: int) -> Retrieval:
        original = retrieve(view, target, facts, budget)
        if target.revision != 0:
            return original
        changed = replace(original, miss_reason=private, follow_up=(private,))
        if case == "side":
            # W00 must withhold the claim when editable-side evidence is absent.
            return replace(changed, status="hit", suggestions=(Suggestion("bad", "other", 1, private, 1),))
        if case == "invalid":
            return replace(changed, status="invalid", queries_used=0)
        if case == "exhausted":
            return replace(changed, status="exhausted", queries_used=0)
        if case == "contradiction":
            return replace(changed, status="hit")
        if case == "foreign_question":
            return replace(changed, pending=(PendingItem("Q-side", private),))
        if case == "foreign_reminder":
            return replace(changed, reminders=(Reminder("other", 1, private),))
        return changed

    monkeypatch.setattr(guidance, "retrieve", result)
    one, two = run_admitted(plan, traces, actor, workers=2)
    archive, other = [json.loads(a.path.read_bytes()) for a in (one, two)]
    assert two.status == "STOPPED" and other["spent"]["api"] == 1 and private not in str(other)
    assert archive["query"]["miss_reason"] == ("unconfirmed action side" if case == "side" else private)
    if case in ("empty", "side"):
        assert one.status == "STOPPED" and archive["spent"]["api"] == 1
        message = archive["decision"]["request"]["messages"][-1]["content"]
        assert private not in message and "w-000002" not in message
        expected = "unconfirmed_action_side" if case == "side" else "no_visible_match"
        assert json.loads(message)["guidance"]["miss_reason"] == expected
    else:
        assert one.status == "UNVERIFIED" and archive["decision"] is None
        assert archive["spent"]["api"] == 0 and archive["spent"]["program"] == 0


def test_filtered_entry_cannot_supply_a_miss_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rsi_eda.memory.binding import Binding
    from rsi_eda.memory.match import LocalFacts, Target
    from rsi_eda.memory.request import canonical_digest
    from rsi_eda.memory.retrieval import PendingItem, Retrieval, retrieve
    from rsi_eda.repair import guidance

    plan, traces, actor = batch(tmp_path, text=True)

    def result(view: Binding, target: Target, facts: LocalFacts, budget: int) -> Retrieval:
        found = retrieve(view, target, facts, budget)
        if not found.rejections:
            return found
        question = "observe gap_dbu"
        item = PendingItem("Q" + canonical_digest(question)[:6], question)
        return replace(found, pending=(item,))

    monkeypatch.setattr(guidance, "retrieve", result)
    first, second = run_admitted(plan, traces, actor, workers=2)
    assert first.status == "STOPPED"
    row = json.loads(second.path.read_bytes())
    assert row["query"]["rejections"] and row["query"]["pending"]
    assert second.status == "UNVERIFIED" and row["spent"]["api"] == 0 and row["decision"] is None


def test_visible_undirected_edges(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    rows = run_isolated_records(plan, traces, actor, workers=2)
    for i, row in enumerate(rows):
        ready = traces[i].ready
        assert ready and row.status == "STOPPED"
        archive = json.loads(row.path.read_bytes())
        request = archive["decision"]["request"]
        shown = request["messages"][1]["content"]
        view = json.loads(shown)
        assert view["targets"] == [f"{t.rule}@{t.key}" for t in ready.parent.policy.targets]
        assert "edge_index" in view
        index = view["edge_index"]
        assert sum(len(roles) for edges in index.values() for roles in edges.values()) == sum(
            len(obj["points"]) for obj in view["objects"])
        assert request["digest"] == actor.route.request(shown).digest
        assert archive["snapshot"] == plan.previous.snapshot_digest
        assert rows[1-i].task_id not in shown and str(tmp_path) not in shown
        assert ("i0001_pad" in request["grammar"]) == bool(i)
        if not i:
            assert index["20/0"]["((17, 0), (17, 16))"] == ["right"]  # closing edge
            assert "i0001_pad" not in shown
            continue
        assert index["20/0"]["((12, 0), (12, 12))"] == ["wall"]
        assert index["20/0"]["((17, 0), (17, 12))"] == ["i0001_pad"]  # reversed
        assert index["20/0"]["((90, 17), (90, 40))"] == ["i0002_pad"]
        assert "((17, 0), (17, 11))" not in index["20/0"]
        pads = [obj for obj in view["objects"] if obj["source"] == "VIA_dev/pad"]
        assert [p["role"] for p in pads] == ["i0001_pad", "i0002_pad"]
        assert pads[0]["path"][0]["rotation"] == 1 and pads[1]["path"][0]["mirror"]
        assert "right" not in request["grammar"].replace("move_right", "")


def test_edge_index_preserves_ambiguity_and_layers() -> None:
    from rsi_eda.wide.workers import visible_edge_index

    shape = Feature("strip", "A", "N", 8, 0, ((-4, 3), (5, 3), (5, 8), (-4, 8)))
    other = replace(shape, role="peer", points=tuple(reversed(shape.points)))
    repeated = replace(shape, role="fold", points=((-4, 3), (5, 3), (-4, 3), (0, 8), (-4, 3)))
    features = (shape, other, repeated, replace(shape, role="mark", datatype=2),
                replace(shape, role="pad", layer=9))
    index = visible_edge_index(features)
    assert index == visible_edge_index(tuple(reversed(features)))
    assert set(index) == {"8/0", "8/2", "9/0"}
    shared = "((-4, 3), (5, 3))"
    assert index["8/0"][shared] == ["fold", "fold", "peer", "strip"]
    assert index["8/2"][shared] == ["mark"] and index["9/0"][shared] == ["pad"]
    assert index["8/0"]["((-4, 3), (-4, 8))"] == ["peer", "strip"]
    assert "((-4, 3), (5, 8))" not in index["8/0"]  # diagonal between non-neighbors
    assert "((-4, 3), (-4, 3))" not in index["8/0"]
    assert visible_edge_index(()) == {}


def test_second_task_settles_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Release the first API answer only after the second worker returns its archive."""
    from concurrent.futures import Future, ThreadPoolExecutor
    from hashlib import sha256
    from threading import Event
    from typing import Any
    from rsi_eda.wide.workers import TaskArchive, run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    gate = Barrier(2, timeout=3)
    start = RecordedService.start
    submit = ThreadPoolExecutor.submit
    second_done = Event()
    finished: list[TaskArchive] = []

    def completed(job: Future[Any]) -> None:
        result = job.result()
        if isinstance(result, TaskArchive):
            finished.append(result)
            if result.task_id == "w-000002":
                second_done.set()

    def observe(pool: ThreadPoolExecutor, *args: Any, **kwargs: Any) -> Future[Any]:
        job = submit(pool, *args, **kwargs)
        job.add_done_callback(completed)
        return job

    def overlapping(service: RecordedService, request: Request,
                    timeout: float | None) -> Callable[[], Answer]:
        answer = start(service, request, timeout)
        gate.wait()
        if json.loads(request.messages[-1].content)["task_id"] == "w-000001":
            def wait() -> Answer:
                assert second_done.wait(3)
                second, = finished
                assert second.status == "STOPPED"
                assert sha256(second.path.read_bytes()).hexdigest() == second.digest
                return answer()
            return wait
        return answer

    monkeypatch.setattr(ThreadPoolExecutor, "submit", observe)
    monkeypatch.setattr(RecordedService, "start", overlapping)
    rows = run_isolated_records(plan, traces, actor, 2)
    assert finished == list(reversed(rows))
    assert [row.status for row in rows] == ["STOPPED", "STOPPED"]
    order = [e.request.task_id for e in actor.accounts.group.events
             if e.request.resource == "api" and e.state == "completed"]
    assert order == ["w-000002", "w-000001"]
    assert [row.task_id for row in rows] == list(reversed(order))
    for i, row in enumerate(rows):
        sealed = json.loads(row.path.read_bytes())
        assert sealed["spent"] == dict(api=1, drc=2+i, measure=0, program=0, preview=0, sanity=0)
        assert [s["revision"] for s in sealed["steps"]] == list(range(i+1))
        ledger = actor.accounts.tasks[i]
        assert ledger.events == tuple(e for e in actor.accounts.group.events if e.request.task_id == row.task_id)
    print("worker order", [r.task_id for r in finished], "API order", order, "settled", [row.task_id for row in rows])


def test_task_specific_stops_keep_their_own_evidence(tmp_path: Path) -> None:
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    reasons = (
        "I cannot verify whether translating right preserves connectivity on its net.",
        "I cannot verify clearance from the shared i0002_pad to i0003_block after an edge change.",
    )
    actor = replace(actor, responses=tuple(
        (task, Answer(raw=json.dumps({"stop": reason}, separators=(",", ":"))))
        for (task, _), reason in zip(actor.responses, reasons, strict=True)
    ))
    rows = run_isolated_records(plan, traces, actor, workers=2)
    assert [r.status for r in rows] == ["STOPPED", "STOPPED"]
    for i, (row, role) in enumerate(zip(rows, ("right", "i0002_pad"), strict=True)):
        doc = json.loads(row.path.read_bytes())
        saved = doc["decision"]
        shown = json.loads(saved["request"]["messages"][1]["content"])
        assert role in {o["role"] for o in shown["objects"]}
        reason = saved["decision"]["reason"]
        assert role in reason and "cannot verify" in reason
        assert ("i0002_pad" in reason) == bool(i)
        assert saved["response"] == actor.responses[i][1].raw
        assert json.loads(saved["response"]) == {"stop": reason}
        assert saved["decision"]["program"] is None and doc["submission"] == "NOT_REQUESTED"
        assert doc["snapshot"] == plan.previous.snapshot_digest and not doc["accepted"]
        assert doc["online_calls"] == 0 and doc["spent"] == dict(
            api=1, program=0, preview=0, drc=2+i, measure=0, sanity=0)
        assert "candidate" not in doc and "verdict" not in doc


@pytest.mark.usefixtures("isolated_worker")
@pytest.mark.parametrize("delta", [-4, -3, -2])
def test_multiple_new_locations_keep_the_physical_verdict(tmp_path: Path, delta: int) -> None:
    from hashlib import sha256
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    actor = replace(actor, responses=(
        actor.responses[0], recorded_edit(traces[1], "i0001_pad", "move_left", delta),
    ))
    first, second = run_isolated_records(plan, traces, actor, workers=2)
    doc = json.loads(second.path.read_bytes())
    assert first.status == "STOPPED" and second.status == "REJECTED", doc.get("error")
    assert doc["isolation"]["reaped"] and not doc["accepted"]
    assert doc["verification"]["hard_status"] == "PASSED"
    assert doc["spent"] == dict(api=1, program=1, preview=1, drc=4, measure=0, sanity=0)
    assert actor.accounts.group.balance("drc").charged == 6
    assert actor.accounts.tasks[1].events == tuple(
        e for e in actor.accounts.group.events if e.request.task_id == second.task_id)
    for report in (doc["parent"], doc["candidate"]):
        for key in ("gds", "report"):
            assert sha256(Path(report[key]).read_bytes()).hexdigest() == report[key + "_sha256"]
    verdict = doc["verdict"]
    assert verdict["reason"] == "new_location" and verdict["added"] == 2
    x = 17 + delta
    assert verdict["delta"]["added"] == [
        {"rule": "LOCAL.S.1", "key": f"[((12, 0), (12, 12)), (({x}, 0), ({x}, 12))]", "count": 1},
        {"rule": "LOCAL.S.1", "key": f"[((8, 12), (8, 16)), (({x}, {x-7}), ({x}, 12))]", "count": 1},
    ]


def test_archive_location_counts_preserve_multiplicity() -> None:
    from collections import Counter
    from rsi_eda.gates.locations import Location
    from rsi_eda.wide.workers import archive_locations

    marks = [Location("B", "a"), Location("A", "z"), Location("A", "a"), Location("A", "z")]
    expected = [
        {"rule": "A", "key": "a", "count": 1},
        {"rule": "A", "key": "z", "count": 2},
        {"rule": "B", "key": "a", "count": 1},
    ]
    assert archive_locations(Counter(marks)) == expected
    assert archive_locations(Counter(reversed(marks))) == expected
    assert archive_locations(Counter()) == []


@pytest.mark.usefixtures("isolated_worker")
def test_near_repair_keeps_far_clearance(tmp_path: Path) -> None:
    """On this same parent, shrinking the near pad leaves the remote gap intact."""
    from rsi_eda.wide.workers import run_isolated_records

    plan, traces, actor = worker_pair(tmp_path)
    actor = replace(actor, responses=(
        actor.responses[0],
        recorded_edit(
            traces[1], "i0001_pad", "move_left", 3,
            checkpoint="i0001_pad left edge x=17 faces wall x=12, gap 5 DBU < LOCAL.S.1 minimum 8 DBU",
            adjustment="+3 DBU moves the left edge to x=20 to cover the 3 DBU deficit",
            expected="Near gap reaches 8 DBU, upper edge of i0002_pad unchanged",
        ),
    ))
    first, second = run_isolated_records(plan, traces, actor, workers=2)
    assert first.status == "STOPPED" and second.status == "SIMULATED_PASS"
    doc = json.loads(second.path.read_bytes())
    assert not doc["accepted"] and doc["verification"]["hard_status"] == "PASSED"
    assert doc["verdict"]["delta"] == {
        "added": [], "removed": [dict(doc["policy"]["targets"][0], count=1)], "retained": [],
    }
    changes = {c["object_id"]: c for c in doc["preview"]["changes"]}
    basis = doc["decision"]["decision"]["program"]["basis"]
    assert "i0001_pad left edge x=17" in basis["checkpoint"] and "wall x=12" in basis["checkpoint"]
    assert "5 DBU < LOCAL.S.1 minimum 8 DBU" in basis["checkpoint"]
    assert "+3 DBU" in basis["parameters"]["i0001_pad.delta"] and "8 DBU" in basis["expected"]
    assert changes["i0001_pad"]["new"]["x0"] == 20
    remote = changes["i0002_pad"]
    assert remote["new"]["y0"] == 20 and remote["new"]["y1"] == remote["original"]["y1"] == 40


def connection_inputs(slot: Slot) -> tuple[AdmittedParent, Retrieval, Binding]:
    """In-memory projection of the existing fixtures. No admission or physical checks."""
    binding = slot.binding
    if isinstance(binding, transfer.Binding):
        scene = transfer.describe(binding.material, binding)
    else:
        features = []
        grid = binding.template.spec.grid.dbu_pm
        for plate in binding.material.plates:
            pm = plate.pm
            points = tuple((x // grid, y // grid) for x, y in (
                (pm.x0, pm.y0), (pm.x1, pm.y0), (pm.x1, pm.y1), (pm.x0, pm.y1),
            ))
            features.append(Feature(plate.role, plate.role, plate.net, plate.layer, plate.datatype, points))
        scene = Scene(binding.rule.digest, grid, tuple(features), (binding.goal,))
    charge = replace(binding.charge, input_digest="a" * 64, purpose="initial")
    report = Baseline(binding.material.digest, binding.rule.digest, "full", binding.out / "parent",
                      "a" * 64, binding.out / "report", "b" * 64, (), charge, binding.template.digest, 0)
    target = Target(report.gds_sha256, report.report_sha256, charge.revision, "target",
                    (0, 12), binding.rule.name)
    found = Retrieval("miss", "rank-v1", target, 0, (), (), (), (), "empty", 1, 0, ())
    view = Binding("repair", None, None, None, None, None, "rank-v1", (), "LOADED", "")
    policy = Policy("target_strict", (Location(binding.rule.name, "edge"),))
    return AdmittedParent(scene, report, policy), found, view


def test_visible_task_distinguishes_electrical_and_placement(tmp_path: Path) -> None:
    _, mechanism_slot, transfer_slot = cases(tmp_path)
    for slot, expected in (
        (mechanism_slot, {"net_semantics": "electrical"}),
        (transfer_slot, {"net_semantics": "placement", "status": "unknown"}),
    ):
        parent, found, locked = connection_inputs(slot)
        shown = json.loads(workers.visible_task(slot, parent, found, locked))
        assert shown["connectivity"] == expected
        assert shown["task_id"] == slot.pick.seed.task_id
        assert shown["objects"] == json.loads(json.dumps([asdict(f) for f in parent.scene.features]))
        assert shown["parent"] == parent.report.gds_sha256
        assert shown["guidance"]["status"] == "miss"


def test_endpoint_constraints_use_current_rect_and_both_anchor_extremes(tmp_path: Path) -> None:
    _, slot, sibling = cases(tmp_path)
    parent, found, view = connection_inputs(slot)
    left, right, via = parent.scene.features
    # The parent has moved since registration. The bound must come from this contour.
    right = replace(right, actions=("translate_x", "move_left", "move_right"),
                    points=((18, 0), (30, 0), (30, 16), (18, 16)))
    parent = replace(parent, scene=replace(parent.scene, features=(left, right, via)))
    slot = replace(slot, max_delta=5, endpoints=(
        Endpoint("right", 26, 16), Endpoint("right", 20, 0), Endpoint("right", 23, 5),
        Endpoint("left", 1, 1), Endpoint("left", 2, 2),
    ))
    shown = workers.visible_task(slot, parent, found, view)
    assert sibling.pick.seed.task_id not in shown and str(tmp_path) not in shown
    constraints = json.loads(shown)["endpoint_constraints"]
    assert constraints == {
        "status": "known",
        "by_role": {"left": [[1, 1], [2, 2]], "right": [[20, 0], [23, 5], [26, 16]]},
        "delta_bounds": {"right": {"translate_x": [-4, 2], "move_left": [-5, 2], "move_right": [-4, 5]}},
    }
    assert workers.visible_task(replace(slot, endpoints=slot.endpoints[::-1]), parent, found, view) == shown
    pinned = replace(slot, endpoints=slot.endpoints + (Endpoint("right", 18, 4), Endpoint("right", 30, 8)))
    constraints = json.loads(workers.visible_task(pinned, parent, found, view))["endpoint_constraints"]
    assert constraints["delta_bounds"]["right"]["translate_x"] == [0, 0]


@pytest.mark.parametrize("mirror,y,lo,hi", [(True, 28, -6, 2), (False, 42, -2, 8)])
def test_endpoint_constraints_intersect_rotated_placements(
    tmp_path: Path, mirror: bool, y: int, lo: int, hi: int,
) -> None:
    _, _, slot = cases(tmp_path)
    binding = slot.binding
    assert isinstance(binding, transfer.Binding)
    first, second, block = binding.material.copies
    material = replace(binding.material, copies=(first, replace(second, mirror=mirror), block))
    slot = replace(slot, binding=replace(binding, material=material), endpoints=(
        Endpoint("i0001_pad", 34, 1), Endpoint("i0002_pad", 96, y), Endpoint("wall", 2, 2),
    ))
    shown = json.loads(workers.visible_task(slot, *connection_inputs(slot)))
    # The first placement's +x points along +y at its mirrored peer, -y otherwise.
    # Conversely the peer's +x points along +y at the first placement in either case.
    assert shown["endpoint_constraints"] == {
        "status": "known",
        "by_role": {"i0001_pad": [[34, 1]], "i0002_pad": [[96, y]], "wall": [[2, 2]]},
        "delta_bounds": {
            "i0001_pad": {"move_left": [-10, hi], "move_right": [lo, 10]},
            "i0002_pad": {"move_left": [-10, 1], "move_right": [-6, 10]},
        },
    }
    assert shown["connectivity"]["status"] == "unknown"


@pytest.mark.parametrize("case", [
    "missing", "missing_peer", "foreign", "bool", "outside", "notch", "overflow", "polygon", "path",
])
def test_endpoint_constraints_withhold_unbound_facts(tmp_path: Path, case: str) -> None:
    _, sibling, slot = cases(tmp_path)
    parent, found, view = connection_inputs(slot)
    near, far, wall = slot.endpoints
    if case == "missing":
        slot = replace(slot, endpoints=())
    elif case == "missing_peer":
        slot = replace(slot, endpoints=(near, wall))
    elif case == "foreign":
        slot = replace(slot, endpoints=(*slot.endpoints, Endpoint(sibling.pick.seed.task_id, 11, 3)))
    elif case == "bool":
        slot = replace(slot, endpoints=(replace(near, y=True), far, wall))
    elif case == "outside":
        slot = replace(slot, endpoints=(near, replace(far, x=103), wall))
    elif case == "notch":
        # Inside the bounding box but outside this L-shaped wall.
        slot = replace(slot, endpoints=(near, far, Endpoint("wall", 11, 14)))
    elif case == "overflow":
        slot = replace(slot, endpoints=(near, replace(far, x=far.x + 2**32), wall))
    else:
        peer = next(f for f in parent.scene.features if f.role == far.role)
        changed = (replace(peer, points=((90, 26), (102, 26), (102, 40), (94, 40), (94, 30), (90, 30)))
                   if case == "polygon" else replace(peer, path=peer.path * 2))
        features = tuple(changed if f is peer else f for f in parent.scene.features)
        parent = replace(parent, scene=replace(parent.scene, features=features))
    shown = workers.visible_task(slot, parent, found, view)
    assert sibling.pick.seed.task_id not in shown and str(tmp_path) not in shown
    assert json.loads(shown)["endpoint_constraints"] == {"status": "unknown", "by_role": {}, "delta_bounds": {}}


def transfer_declaration(slot: Slot) -> workers.ConnectionIntent:
    return workers.ConnectionIntent(
        slot.pick.seed.task_id, 0, slot.binding.material.digest, slot.binding.template.digest, "a" * 64,
        (("wall",), ("i0001_cut", "i0001_pad"), ("i0002_cut", "i0002_pad"), ("i0003_block",)),
        ("pin",),
    )


def test_visible_task_only_exposes_the_declared_partition(tmp_path: Path) -> None:
    _, _, slot = cases(tmp_path)
    inputs = connection_inputs(slot)
    before = json.loads(workers.visible_task(slot, *inputs))
    intent = transfer_declaration(slot)
    binding = workers.ConnectionBinding(intent, canonical_digest(intent))
    after = json.loads(workers.visible_task(slot, *inputs, connection=binding))
    assert after.pop("connectivity") == {
        "net_semantics": "placement", "status": "declared", "nonconductive": ["pin"],
        "components": [["wall"], ["i0001_cut", "i0001_pad"],
                       ["i0002_cut", "i0002_pad"], ["i0003_block"]],
    }
    del before["connectivity"]
    assert after == before
    assert len({f["net"] for f in after["objects"]}) == 7
    assert len({f["source"] for f in after["objects"] if f["role"].endswith("_pad")}) == 1


@pytest.mark.parametrize("case", [
    "task", "revision", "material", "template", "parent", "no_pin", "swapped", "missing",
    "overlap", "extra", "empty", "exclusion", "missing_pin", "duplicate_role", "wrong_kind",
    "different_report", "other_query",
])
def test_visible_task_rejects_unbound_or_incomplete_connections(tmp_path: Path, case: str) -> None:
    _, first, second = cases(tmp_path)
    slot = first if case == "wrong_kind" else second
    parent, found, locked = connection_inputs(slot)
    intent = transfer_declaration(second)
    groups = intent.components
    changes = {
        "task": replace(intent, task_id=first.pick.seed.task_id),
        "revision": replace(intent, revision=1),
        "material": replace(intent, material_digest=first.binding.material.digest),
        "template": replace(intent, template_digest=first.binding.template.digest),
        "parent": replace(intent, parent_digest="c" * 64),
        "swapped": replace(intent, components=(groups[0], ("i0002_cut", "i0001_pad"),
                                               ("i0001_cut", "i0002_pad"), groups[3])),
        "missing": replace(intent, components=groups[:-1]),
        "overlap": replace(intent, components=(*groups, ("wall",))),
        "extra": replace(intent, components=(*groups, ("left",))),
        "empty": replace(intent, components=(*groups, ())),
        "exclusion": replace(intent, nonconductive=("wall", "pin")),
        "missing_pin": replace(intent, nonconductive=()),
    }
    if case == "duplicate_role":
        features = parent.scene.features
        parent = replace(parent, scene=replace(parent.scene, features=(*features, features[0])))
    if case == "different_report":
        parent = replace(parent, report=replace(parent.report, registration=first.binding.template.digest))
    if case == "other_query":
        found = replace(found, target=replace(found.target, parent_digest="c" * 64))
    value = changes.get(case, intent)
    # Even an independently pinned declaration must agree with the actual admission.
    expected = canonical_digest(intent if case == "swapped" else value)
    connection = workers.ConnectionBinding(value, "" if case == "no_pin" else expected)
    with pytest.raises(ValueError, match="connection"):
        workers.visible_task(slot, parent, found, locked, connection=connection)


def test_connection_dispatch_is_task_local(tmp_path: Path) -> None:
    plan, a, b = cases(tmp_path)
    intent = transfer_declaration(b)
    connection = workers.ConnectionBinding(intent, canonical_digest(intent))
    bindings = workers.connections_by_task(plan, (connection,))
    assert bindings == {b.pick.seed.task_id: connection}
    for slot, kind in ((a, "electrical"), (b, "placement")):
        shown = workers.visible_task(slot, *connection_inputs(slot),
                                     connection=bindings.get(slot.pick.seed.task_id))
        value = json.loads(shown)["connectivity"]
        assert value["net_semantics"] == kind
        assert ("components" in value) == (slot is b)
    for invalid in ((connection, connection),
                    (replace(connection, intent=replace(intent, task_id=a.pick.seed.task_id)),),
                    (replace(connection, intent=replace(intent, task_id="foreign")),)):
        with pytest.raises(ValueError, match="connection"):
            workers.connections_by_task(plan, invalid)


@pytest.mark.parametrize("case", ["run", "batch", "kind", "purpose"])
def test_connection_context_rejects_foreign_parent_receipt(tmp_path: Path, case: str) -> None:
    _, _, slot = cases(tmp_path)
    parent, found, locked = connection_inputs(slot)
    intent = transfer_declaration(slot)
    value = workers.ConnectionBinding(intent, canonical_digest(intent))
    charge = parent.report.charge
    if case == "run":
        charge = replace(charge, run_id="other")
    elif case == "batch":
        charge = replace(charge, batch_id="other")
    elif case == "purpose":
        charge = replace(charge, purpose="candidate")
    else:
        slot = replace(slot, pick=replace(slot.pick, seed=replace(slot.pick.seed, purpose="mechanism")))
    parent = replace(parent, report=replace(parent.report, charge=charge))
    with pytest.raises(ValueError, match="connection"):
        workers.visible_task(slot, parent, found, locked, connection=value)


def flash_pair(root: Path, monkeypatch: pytest.MonkeyPatch, *, text: bool = False, previews: int = 2) -> tuple[
    BatchPlan, tuple[AdmissionTrace, ...], "workers.DeepSeekActor",
]:
    """Simulate the W09 receipts and physical report reader. No admission or physical checks."""
    from hashlib import sha256
    from unittest.mock import MagicMock

    from rsi_eda.actor.model_service import DeepSeekApproval, DeepSeekRoute
    from rsi_eda.gates.g1 import Admission
    from rsi_eda.runtime.budget import reserve
    from rsi_eda.wide.admission import Initial, Step
    from rsi_eda.wide.allocation import Funds
    from rsi_eda.wide.mechanism_backend import Environment

    base, a, b = cases(root)
    facts = FactRegistry({}, frozenset({a.binding.rule.digest}))
    memory = root / "memory"
    library = initialize(memory, "runtime-publisher", facts)
    snapshot = SnapshotRef(library.snapshot_id, library.snapshot_sha256)
    request = BindingRequest("repair", facts, snapshot_ref=snapshot, expected_commit=library.genesis_commit_id)
    if text:
        request = with_text(ObjectStore(memory), library.genesis_commit_id, a.binding.rule.digest)
    assert request.expected_commit and request.snapshot_ref
    base = replace(base, previous=replace(base.previous, commit=request.expected_commit,
                                          snapshot_digest=request.snapshot_ref.sha256))
    plan = reserve_workers(base, previews=previews)
    accounts = WorkerAccounts(plan, seconds=30, api_timeout=5)
    route = DeepSeekRoute(512)
    approvals = []
    admissions = []
    for i, pick in enumerate(plan.selected):
        slot = replace((a, b)[i], pick=pick)
        binding = slot.binding
        parent, found, locked = connection_inputs(slot)
        report = parent.report
        task = slot.pick.seed.task_id
        binding.out.mkdir(parents=True, exist_ok=True)
        report.gds.write_bytes(("fixture-parent-" + task).encode())
        report.report.write_bytes(b"fixture-report")
        digest = sha256(report.gds.read_bytes()).hexdigest()
        charge = replace(report.charge, resource="drc", input_digest=digest, event_id=task + "/initial")
        report = replace(report, gds_sha256=digest, report_sha256=sha256(report.report.read_bytes()).hexdigest(),
                         charge=charge)
        parent = replace(parent, report=report)
        found = replace(found, target=replace(found.target, parent_digest=digest, report_digest=report.report_sha256))
        shown = workers.visible_task(slot, parent, found, locked)
        approvals.append((task, DeepSeekApproval("a"*64, "a"*64, "a"*64, route.request(shown).digest)))
        # Seed only the synthetic initial charge that W09 would have handed to W10.
        ledger = accounts.tasks[i]
        permit = reserve(ledger, charge)
        permit.start(lambda _: None)
        permit.complete()
        env = Environment(binding.template, binding.permissions, binding.rule, ledger, binding.charge,
                          binding.out, slot.bounds, slot.max_delta, slot.endpoints, slot.via_links)
        step = Step(0, 0, None, "", (), "fixture", digest, Funds(initial=1),
                    Admission("ADMITTED", "fixture"), (charge,))
        (binding.out / "admission-v0-t0.json").write_bytes(b"synthetic-admission")
        sample = MagicMock(spec=mechanism.ResolvedScene if not i else transfer.ResolvedScene)
        ready = Initial(sample, parent, env, binding)
        admissions.append(AdmissionTrace(slot, (step,), ready, plan))
    proof = MagicMock(status="VERIFIED", report_sha256=sha256(b"fixture-report").hexdigest(),
                      markers=(Location(a.binding.rule.name, "edge"),))
    monkeypatch.setattr(workers, "_evidence", MagicMock(return_value=proof))
    monkeypatch.setattr(workers, "verify_trace", MagicMock(return_value=None))
    actor = workers.DeepSeekActor(request, ObjectStore(memory), accounts, route,
                                  tuple(approvals), secret="synthetic-actor-only")
    return plan, tuple(admissions), actor


def test_deepseek_batch_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from typing import cast
    from unittest.mock import MagicMock

    from rsi_eda.actor.model_service import Approval, DeepSeekApproval

    wire = MagicMock()
    local = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    monkeypatch.setattr(http.client, "HTTPConnection", local)
    plan, traces, actor = flash_pair(tmp_path / "denied", monkeypatch)
    assert actor.secret not in repr(actor)
    first, (task, grant) = actor.approvals
    old = cast(DeepSeekApproval, Approval(grant.manifest, grant.user, grant.s0, grant.request_digest))
    for invalid in (old, replace(grant, s0="b"*64), replace(grant, request_digest="0"*64),
                    replace(grant, manifest="e"*64, user="e"*64, s0="e"*64)):
        with pytest.raises(ValueError, match="approval"):
            workers.run_deepseek(plan, traces, replace(actor, approvals=(first, (task, invalid))), 2)
    with pytest.raises(ValueError):
        workers.run_local(plan, traces, cast(workers.LocalActor, actor), 2)
    with pytest.raises(ValueError):
        workers.run_deepseek(plan, traces, replace(actor, secret=""), 2)
    with pytest.raises(ValueError):
        workers.run_deepseek(plan, traces, replace(actor, approvals=(first,)), 2)
    assert actor.accounts.group.balance("api").charged == 0 and not wire.called and not local.called
    plan, traces, actor = flash_pair(tmp_path / "approved", monkeypatch)
    gate = Barrier(2, timeout=3)
    seen: dict[str, str] = {}

    def connection(host: str, *, timeout: float) -> MagicMock:
        assert host == "api.deepseek.com"
        conn = MagicMock()

        def respond() -> MagicMock:
            body = json.loads(conn.request.call_args.args[2])
            messages = body["messages"]
            assert len(messages) == 2 and body["model"] == "deepseek-flash"
            visible = messages[1]["content"]
            own = json.loads(visible)["task_id"]
            seen[own] = visible
            gate.wait()
            response = MagicMock(status=200)
            response.read.return_value = json.dumps({
                "model": body["model"], "usage": dict(prompt_tokens=40, completion_tokens=8, total_tokens=48),
                "choices": [{"message": {"role": "assistant", "content": '{"stop":"missing edge evidence"}'},
                             "finish_reason": "stop"}],
            }).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    wire.side_effect = connection
    results = workers.run_deepseek(plan, traces, actor, 2)
    assert [r.status for r in results] == ["STOPPED", "STOPPED"]
    for i, result in enumerate(results):
        doc = json.loads(result.path.read_bytes())
        assert result.task_id == plan.selected[i].seed.task_id
        assert results[1-i].task_id not in seen[result.task_id]
        assert all(x not in seen[result.task_id] for x in ("baseline", "patch", "seed", str(tmp_path)))
        assert doc["route_kind"] == "deepseek-flash" and doc["snapshot"] == plan.previous.snapshot_digest
        assert doc["decision"]["request"]["digest"] == actor.approvals[i][1].request_digest
        assert doc["decision"]["request"]["messages"][1]["content"] == seen[result.task_id]
        assert actor.secret not in str(doc)
    assert wire.call_count == 2 and not local.called


@pytest.mark.parametrize("failed_index", [1, 0])
def test_deepseek_archived_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_index: int) -> None:
    import http.client
    from hashlib import sha256
    from threading import Event
    from unittest.mock import MagicMock

    plan, traces, actor = flash_pair(tmp_path, monkeypatch)
    usage = dict(prompt_tokens=60, completion_tokens=8, total_tokens=68,
                 prompt_cache_hit_tokens=10, prompt_cache_miss_tokens=50)
    both_launched = Barrier(2, timeout=3)
    failure_seen = Event()
    order: list[str] = []

    def connection(host: str, *, timeout: float) -> MagicMock:
        conn = MagicMock()

        def respond() -> MagicMock:
            body = json.loads(conn.request.call_args.args[2])
            task = json.loads(body["messages"][1]["content"])["task_id"]
            response = MagicMock()
            both_launched.wait()
            if task == plan.selected[failed_index].seed.task_id:
                response.status = 503
                response.read.return_value = json.dumps({"error": actor.secret}).encode()
                order.append(task)
                failure_seen.set()
            else:
                assert failure_seen.wait(3)
                order.append(task)
                response.status = 200
                response.read.return_value = json.dumps({
                    "model": "deepseek-flash", "usage": usage,
                    "choices": [{"message": {"role": "assistant", "content": '{"stop":"unresolved edge"}'},
                                 "finish_reason": "stop"}],
                }).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    wire = MagicMock(side_effect=connection)
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    results = workers.run_deepseek(plan, traces, actor, 2)
    assert [r.task_id for r in results] == [p.seed.task_id for p in plan.selected]
    assert order == [results[failed_index].task_id, results[1-failed_index].task_id]
    assert results[failed_index].status == "UNVERIFIED" and results[1-failed_index].status == "STOPPED"
    rows = [json.loads(r.path.read_bytes()) for r in results]
    ok, failed = rows[1-failed_index], rows[failed_index]
    assert ok["provider_usage"] == ok["decision"]["usage"] == usage
    assert ok["transport"]["usage_known"] and ok["transport"]["stage"] == "complete"
    assert failed["transport"]["http_status"] == 503 and failed["transport"]["stage"] == "http"
    assert not failed["transport"]["usage_known"] and not failed["provider_usage"]
    assert failed["provider_reply"] is None
    for row, trace in zip(rows, traces, strict=True):
        assert trace.ready
        parent = trace.ready.parent.report
        assert sha256(parent.gds.read_bytes()).hexdigest() == parent.gds_sha256
        assert not row["accepted"] and row["submission"] == "NOT_REQUESTED" and "candidate" not in row
        assert row["spent"]["api"] == row["online_calls"] == 1
        assert row["spent"]["program"] == row["spent"]["preview"] == 0
        assert row["spent"]["drc"] == 1  # Only the simulated initial receipt.
        assert all(e["request"]["task_id"] == row["task_id"] for e in row["events"])
        assert actor.secret not in str((row, actor.accounts.group.events))
    balance = actor.accounts.group.balance("api")
    assert (balance.charged, balance.completed, balance.failed) == (2, 1, 1)
    with pytest.raises(ValueError):
        workers.run_deepseek(plan, traces, actor, 2)
    assert wire.call_count == 2


@pytest.mark.parametrize("manifest", ["", "not-a-manifest"])
def test_deepseek_rejects_invalid_manifest_before_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: str,
) -> None:
    import http.client
    from unittest.mock import MagicMock

    plan, traces, actor = flash_pair(tmp_path, monkeypatch)
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    grants = tuple((task, replace(a, manifest=manifest, user=manifest, s0=manifest)) for task, a in actor.approvals)
    with pytest.raises(ValueError, match="approval"):
        workers.run_deepseek(plan, traces, replace(actor, approvals=grants), 2)
    assert not wire.called and not actor.accounts.group.balance("api").charged


@pytest.mark.parametrize("cause", ["digest", "query"])
def test_deepseek_failed_preflight_seals_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str,
) -> None:
    import http.client
    from unittest.mock import MagicMock

    from rsi_eda.repair.guidance import FocusResult

    plan, traces, actor = flash_pair(tmp_path, monkeypatch, text=True)
    first, (task, grant) = actor.approvals
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    # Use the frozen misses after the actual first-task measurement.
    responses: list[FocusResult | Exception] = []
    for trace in traces:
        assert trace.ready
        report = trace.ready.parent.report
        found = connection_inputs(trace.slot)[1]
        target = replace(found.target, parent_digest=report.gds_sha256, report_digest=report.report_sha256)
        responses.append(FocusResult(replace(found, target=target), {}))
    if cause == "digest":
        actor = replace(actor, approvals=(first, (task, replace(grant, request_digest="0"*64))))
    else:
        responses[1] = ValueError("synthetic-actor-only")
    query = MagicMock(side_effect=responses)
    monkeypatch.setattr(workers, "query_focus", query)
    with pytest.raises(ValueError, match="approval") as failed:
        workers.run_deepseek(plan, traces, actor, 2)
    assert not wire.called and not actor.accounts.group.balance("api").charged
    assert actor.accounts.group.balance("measure").charged == 1 and query.call_count == 2
    assert actor.secret not in str(failed.value)
    assert isinstance(failed.value, workers.ExternalPreflightError)
    assert [r.task_id for r in failed.value.archives] == [p.seed.task_id for p in plan.selected]
    for i, trace in enumerate(traces):
        archive = trace.slot.binding.out / "worker/archive.json"
        assert archive.is_file()
        row = json.loads(archive.read_bytes())
        assert row["status"] == "UNVERIFIED" and row["online_calls"] == row["spent"]["api"] == 0
        assert row["spent"]["measure"] == int(i == 0)
        events = [asdict(e) for e in actor.accounts.tasks[i].events]
        assert row["events"] == json.loads(json.dumps(events, default=str))
        assert actor.secret not in str(row)


def test_deepseek_missing_admission_blocks_both_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock

    plan, (one, two), actor = flash_pair(tmp_path, monkeypatch)
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    denied = replace(two.steps[0], result=replace(two.result, status="REJECTED"))
    traces = (one, replace(two, ready=None, steps=(denied,)))
    with pytest.raises(workers.ExternalPreflightError) as failure:
        workers.run_deepseek(plan, traces, replace(actor, approvals=actor.approvals[:1]), 1)
    assert [r.status for r in failure.value.archives] == ["UNVERIFIED", "NOT_ADMITTED"]
    assert not actor.accounts.group.balance("api").charged and not wire.called


def test_deepseek_rejects_budget_reduced_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    from unittest.mock import MagicMock

    plan, traces, actor = flash_pair(tmp_path, monkeypatch, previews=1)
    assert len(plan.selected) == len(traces) == len(actor.approvals) == 1
    wire = MagicMock()
    monkeypatch.setattr(http.client, "HTTPSConnection", wire)
    with pytest.raises(ValueError, match="complete pair"):
        workers.run_deepseek(plan, traces, actor, 1)
    assert not wire.called and not actor.accounts.group.balance("api").charged


@pytest.mark.parametrize("failure", ["connect", "http", "protocol", "archive", "parent",
                                      "response-close", "connection-close"])
@pytest.mark.parametrize("fast", [0, 1])
def test_deepseek_failure_before_sibling_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, fast: int
) -> None:
    import http.client
    from collections.abc import Callable
    from concurrent.futures import Future, ThreadPoolExecutor
    from threading import Event, local
    from unittest.mock import MagicMock

    plan, traces, actor = flash_pair(tmp_path, monkeypatch)
    first, pending = MagicMock(), MagicMock()
    both = Barrier(2, timeout=3)
    failed = Event()
    slot = local()
    submit = ThreadPoolExecutor.submit
    order = iter((0, 1))

    def schedule(pool: ThreadPoolExecutor, fn: Callable[..., object], *args: object) -> Future[object]:
        index = next(order)

        def work() -> object:
            slot.index = index
            try:
                return fn(*args)
            finally:
                if index == fast:
                    failed.set()

        return submit(pool, work)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", schedule)

    def early() -> None:
        both.wait()
        if failure == "connect":
            raise OSError("unreachable")

    def late() -> None:
        both.wait()
        assert failed.wait(3)

    first.connect.side_effect = early

    def read(size: int) -> bytes:
        if failure == "protocol":
            return b"!"
        trace = traces[fast]
        if failure == "archive":
            (trace.slot.binding.out / "worker" / "archive.json").touch()
        elif failure == "parent":
            assert trace.ready
            trace.ready.parent.report.gds.write_bytes(b"corrupted synthetic receipt")
        return json.dumps({
            "model": actor.route.model, "usage": dict(prompt_tokens=20, completion_tokens=8, total_tokens=28),
            "choices": [{"message": {"role": "assistant", "content": '{"stop":"insufficient evidence"}'},
                         "finish_reason": "stop"}],
        }).encode()

    response = first.getresponse.return_value
    response.status = 500 if failure == "http" else 200
    response.read.side_effect = read
    if failure == "response-close":
        response.close.side_effect = OSError("response cleanup")
    elif failure == "connection-close":
        first.close.side_effect = OSError("connection cleanup")
    pending.connect.side_effect = late

    def connection(host: str, *, timeout: float) -> MagicMock:
        return first if slot.index == fast else pending

    monkeypatch.setattr(http.client, "HTTPSConnection", connection)
    results = workers.run_deepseek(plan, traces, actor, 2)
    assert failed.is_set() and not pending.request.called
    assert first.request.call_count == int(failure != "connect")
    assert results[1-fast].status == "UNVERIFIED"
    assert json.loads(results[1-fast].path.read_bytes())["decision"]["state"] == "not_started"
    if failure == "archive":
        assert results[fast].status == "UNSEALED"
        return
    rows = [json.loads(r.path.read_bytes()) for r in results]
    assert [row["task_id"] for row in rows] == [p.seed.task_id for p in plan.selected]
    if failure in ("response-close", "connection-close"):
        winner = rows[fast]
        assert results[fast].status == "STOPPED" and winner["transport"]["cleanup_failed"]
        assert winner["decision"]["state"] == "completed" and winner["transport"]["started"]
        assert winner["decision"]["response"] == winner["provider_reply"] == '{"stop":"insufficient evidence"}'
        assert winner["decision"]["usage"] == winner["provider_usage"] == {
            "prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28,
        }
    else:
        assert all(r.status == "UNVERIFIED" for r in results)
    assert sum(row["online_calls"] for row in rows) == int(failure != "connect")
    for row in rows:
        assert row["spent"]["api"] == 1 and not row["accepted"]
        assert row["spent"]["program"] == row["spent"]["preview"] == 0
        if not row["online_calls"]:
            assert row["decision"]["state"] == "not_started"


@pytest.mark.parametrize("limit", [16384, 50])
def test_deepseek_overlimit_edit_never_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    import http.client
    from unittest.mock import MagicMock

    plan, traces, actor = flash_pair(tmp_path, monkeypatch)
    if limit != 16384:
        actor = replace(actor, input_limit=limit)
    usage = dict(prompt_tokens=limit+1, completion_tokens=8, total_tokens=limit+9)
    from rsi_eda.actor.request import decode
    replies: dict[str, str] = {}
    both = Barrier(2, timeout=3)

    def connection(host: str, *, timeout: float) -> MagicMock:
        conn = MagicMock()

        def respond() -> MagicMock:
            both.wait()
            messages = json.loads(conn.request.call_args.args[2])["messages"]
            shown = json.loads(messages[1]["content"])
            role = shown["objects"][0]["role"]
            raw = json.dumps(dict(program=f"edit({role!r}, 'translate_x', -2)\nverify()", edit=dict(
                target=shown["targets"][0], checkpoint="gap 7", parameters={role + ".delta": "margin to limit"},
                expected="increase gap", recheck=["local gap"]), references=[], submit=True))
            assert decode(json.loads(raw), "act").kind == "edit"
            replies[shown["task_id"]] = raw
            response = MagicMock(status=200)
            response.read.return_value = json.dumps({
                "model": actor.route.model, "usage": usage,
                "choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}],
            }).encode()
            return response

        conn.getresponse.side_effect = respond
        return conn

    monkeypatch.setattr(http.client, "HTTPSConnection", MagicMock(side_effect=connection))
    results = workers.run_deepseek(plan, traces, actor, 2)
    assert [r.task_id for r in results] == [p.seed.task_id for p in plan.selected]
    for result in results:
        row = json.loads(result.path.read_bytes())
        assert result.status == "UNVERIFIED" and row["decision"]["decision"] is None
        assert row["provider_usage"] == row["decision"]["usage"] == usage
        assert row["provider_reply"] == replies[result.task_id] and row["transport"]["stage"] == "usage"
        assert row["input_limit_exceeded"] is True and row["input_limit"] == limit
        assert row["spent"]["api"] == row["online_calls"] == row["spent"]["drc"] == 1
        assert row["spent"]["program"] == row["spent"]["preview"] == 0
        assert row["submission"] == "NOT_REQUESTED" and "candidate" not in row


def test_target_edge_owners_only_from_current_contours(tmp_path: Path) -> None:
    _, flat, shared = cases(tmp_path)
    for slot, height, roles, sibling in (
        (flat, 16, ["left", "right"], shared),
        (shared, 12, ["wall", "i0001_pad"], flat),
    ):
        parent, found, view = connection_inputs(slot)
        pair = [((12, 0), (12, height)), ((26, 0), (26, height))]
        parent = replace(parent, policy=Policy("target_strict", (Location(slot.binding.rule.name, repr(pair)),)))
        shown = workers.visible_task(slot, parent, found, view)
        assert sibling.pick.seed.task_id not in shown and str(tmp_path) not in shown
        data = json.loads(shown)
        row, = data["target_edge_facts"]
        assert row["target"] == data["targets"][0]
        assert row["x_spacing_dbu"] == {"left_x": 12, "right_x": 26, "measured": 14,
                                       "minimum": slot.binding.rule.spacing_dbu,
                                       "left_role": roles[0], "right_role": roles[1]}
        assert (row["layer"], row["datatype"]) == (20, 0)
        for i, edge in enumerate(row["edges"]):
            assert edge["edge"] == [[pair[i][0][0], 0], [pair[i][1][0], height]]
            assert edge["roles"] == [roles[i]] and edge["status"] == "unique"
        assert len(row["edges"]) == 2  # Right closes the contour, pad runs in reverse.


def test_target_edge_occurrences_and_unresolved_keys(tmp_path: Path) -> None:
    _, slot, _ = cases(tmp_path)
    parent, found, view = connection_inputs(slot)
    left = parent.scene.features[0]
    other = replace(left, role="peer", points=tuple(reversed(left.points)))
    twice = replace(left, role="fold", points=((12, 0), (12, 16), (12, 0), (10, 7)))
    objects = (other, twice, left, replace(left, datatype=2, role="mark"), replace(left, layer=21, role="pad"))
    key = "[((12, 0), (12, 16)), ((26, 0), (26, 9))]"
    invalid = ["edge", key + " # extra", key.replace("12", "012"), key.replace("12", "True"),
               key.replace("(12, 16)", "(12, 0)"), key.replace("12", "12.0")]
    targets = tuple(Location(slot.binding.rule.name, k) for k in (key, *invalid)) + (Location("foreign", key),)
    parent = replace(parent, scene=replace(parent.scene, features=objects), policy=Policy("target_strict", targets))
    data = json.loads(workers.visible_task(slot, parent, found, view))
    facts = data["target_edge_facts"]
    assert [entry["target"] for entry in facts] == data["targets"]
    first, missing = facts[0]["edges"]
    assert first["status"] == "multiple" and first["roles"] == ["fold", "fold", "left", "peer"]
    assert [owner["role"] for owner in first["identities"]] == first["roles"]
    assert missing["status"] == "unknown" and missing["roles"] == [] and missing["identities"] == []
    assert all(item["status"] == "unknown" and item["edges"] == [] for item in facts[1:])


def test_target_identity_uses_electrical_or_declared_members(tmp_path: Path) -> None:
    _, flat, shared = cases(tmp_path)
    for slot, height in ((flat, 16), (shared, 12)):
        parent, found, view = connection_inputs(slot)
        key = repr([((12, 0), (12, height)), ((26, 0), (26, height))])
        parent = replace(parent, policy=Policy("target_strict", (Location(slot.binding.rule.name, key),)))
        before = asdict(parent)
        data = json.loads(workers.visible_task(slot, parent, found, view))
        first, second = data["target_edge_facts"][0]["edges"]
        if slot is flat:
            assert first["identities"] == [dict(role="left", source="left", path=[], same_source=["left"],
                                               semantics="electrical", net_label="a", state="named",
                                               members=["left", "via"])]
            assert second["identities"][0]["members"] == ["right"]
        else:
            assert second["identities"][0]["state"] == "unknown"
            assert second["identities"][0]["members"] == []
            intent = transfer_declaration(slot)
            binding = workers.ConnectionBinding(intent, canonical_digest(intent))
            declared = json.loads(workers.visible_task(slot, parent, found, view, connection=binding))
            left, right = declared.pop("target_edge_facts")[0]["edges"]
            assert left["identities"][0]["members"] == ["wall"]
            assert right["identities"] == [dict(
                role="i0001_pad", source="VIA_dev/pad", same_source=["i0001_pad", "i0002_pad"],
                path=[dict(placement="i0001", definition="VIA_dev", rotation=1, mirror=False)],
                semantics="placement", net_label="i0001/pad", state="declared",
                members=["i0001_cut", "i0001_pad"],
            )]
            data.pop("target_edge_facts")
            data.pop("connectivity")
            declared.pop("connectivity")
            assert declared == data
        assert asdict(parent) == before


def test_target_identity_preserves_exclusions_and_rejects_conflicts(tmp_path: Path) -> None:
    _, flat, shared = cases(tmp_path)
    parent, found, view = connection_inputs(shared)
    key = "[((12, 0), (12, 12)), ((26, 0), (26, 12))]"
    parent = replace(parent, policy=Policy("target_strict", (Location(shared.binding.rule.name, key),)))
    intent = transfer_declaration(shared)
    excluded = replace(intent, components=intent.components[1:], nonconductive=("wall", "pin"))
    binding = workers.ConnectionBinding(excluded, canonical_digest(excluded))
    shown = json.loads(workers.visible_task(shared, parent, found, view, connection=binding))
    owner, = shown["target_edge_facts"][0]["edges"][0]["identities"]
    assert owner["state"] == "nonconductive" and owner["members"] == []
    for bad in (replace(intent, task_id=flat.pick.seed.task_id), replace(intent, nonconductive=("wall", "pin"))):
        with pytest.raises(ValueError, match="connection"):
            workers.visible_task(shared, parent, found, view,
                                 connection=workers.ConnectionBinding(bad, canonical_digest(bad)))
    parent, found, view = connection_inputs(flat)
    left = parent.scene.features[0]
    collision = replace(left, source="other", net="unrelated")
    scene = replace(parent.scene, features=(*parent.scene.features, collision))
    with pytest.raises(ValueError, match="role"):
        workers.visible_task(flat, replace(parent, scene=scene), found, view)


@pytest.mark.parametrize("case", ["fixed", "single", "duplicate", "absent_net"])
def test_incomplete_endpoint_sets_do_not_authorize_intervals(tmp_path: Path, case: str) -> None:
    _, flat, shared = cases(tmp_path)
    slot = shared if case == "fixed" else flat
    parent, found, view = connection_inputs(slot)
    endpoints = slot.endpoints[:-1]
    if case == "duplicate":
        endpoints += (endpoints[-1],)
    elif case == "absent_net":
        endpoints = slot.endpoints[2:]
    text = workers.visible_task(replace(slot, endpoints=endpoints), parent, found, view)
    assert json.loads(text)["endpoint_constraints"] == {"status": "unknown", "by_role": {}, "delta_bounds": {}}
