import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.memory.evidence import ArtifactRef, EvidenceRecord
from rsi_eda.memory.learn import ProposerDecision
from rsi_eda.wide.allocation import BatchPlan, Funds
from rsi_eda.wide.coverage import summarize_batch
from rsi_eda.wide.feedback import Policy, route_feedback
from rsi_eda.wide.prefix import seal_prefix
from rsi_eda.wide.settlement import BatchLedger, Publisher, settle_batch
from rsi_eda.wide.stopping import Progress, StopPolicy, WideDecision, next_batch
from rsi_eda.wide.workers import TaskArchive
from .test_coverage import archived, seal, stage
from .test_settlement import world
from .test_stopping import REQUIRED


def sample(root: Path, mode: str = "normal") -> tuple[WideDecision, Publisher]:
    base, _, pub = world(root, [])
    plan = replace(base, remaining=base.remaining + Funds(api=1))
    snap = pub.request.snapshot_ref
    assert snap
    archives = tuple(archived(root / "batch", plan, i, (stage(p.seed.task_id, 0),), snapshot_id=snap.snapshot_id)
                     for i, p in enumerate(plan.selected))
    # Controlled resolved geometry, sealed into each admission before Learn.
    if mode == "denied":
        pub = replace(pub, policy=replace(pub.policy, permits=()))
    if mode == "rejected":
        pub = replace(pub, proposer=lambda _: ProposerDecision("add", "invalid", ("outside",)))
    if mode == "evidence":
        artifacts = {"input": b"in", "candidate": b"trial", "report": b"report"}
        refs = [ArtifactRef(name, sha256(raw).hexdigest()) for name, raw in artifacts.items()]
        item = EvidenceRecord("evidence-00009", "controlled", "w-000001", 0, 0, "wide",
                              "development", True, True, refs[0], refs[1], refs[2], "bundle",
                              "translate", (1, 3), "dbu", "PASSED", "succeeded")
        pub.policy.archive.seal(item, artifacts)
        pub = replace(pub, evidence=((item.task_id, (item.evidence_id,)),))
    return finish(plan, archives, pub, StopPolicy(1, 3, 2, REQUIRED)), pub


def finish(plan: BatchPlan, archives: tuple[TaskArchive, ...], pub: Publisher,
           policy: StopPolicy, history: Progress = Progress()) -> WideDecision:
    enriched = []
    for task in archives:
        data = json.loads(task.path.read_bytes())
        source = Path(next(iter(data["artifacts"])))
        initial = json.loads(source.read_bytes())
        placement = initial["ready"]["sample"]["placement"]
        placement.update(split="development", key={"digest": data["steps"][-1]["signature"]},
                         sample={"scene": {"role": task.task_id, "bounds": [0, 0, 4, 8]}})
        data["artifacts"][str(source)] = seal(source, initial)
        enriched.append(replace(task, digest=seal(task.path, data)))
    settled = settle_batch(plan, tuple(enriched), pub, BatchLedger())
    report = summarize_batch(plan, tuple(enriched))
    prior = tuple((c, ("shared",)) for c, count in plan.previous.independent if count)
    feedback = route_feedback(report, (), Policy(2, 2, prior_families=prior))
    # These controlled slots use one initial per version and one Actor and Learn per task.
    start = plan.remaining
    n = len(report.tasks)
    versions = n + report.revisions
    end = Funds(start.generation - versions, start.baseline, start.initial - versions,
                start.candidate, start.settlement - sum(settled.calls), start.api - n)
    return next_batch(settled, report, feedback, policy, end, history)


def test_wide_prefix_restart(tmp_path: Path) -> None:
    decision, pub = sample(tmp_path)
    ref = tmp_path / "prefix.json"
    prefix = seal_prefix(ref, (decision,), pub.store, pub.policy.registry)
    assert prefix.state["commit"] == decision.settlement.receipts[-1].commit_id
    assert prefix.state["snapshot"]["sha256"] == decision.report.plan.previous.snapshot_digest
    batch = prefix.state["batches"][0]
    assert batch["queues"]["need_families"] == list(decision.queues.need_families)
    assert batch["samples"][0]["sample"]["scene"]["bounds"] == [0, 0, 4, 8]
    assert batch["remaining"]["api"] == 1
    (pub.store.root / "current.json").unlink()
    command = """
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from rsi_eda.wide.prefix import restore_prefix
from rsi_eda.memory.binding import bind
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry
p = restore_prefix(Path(sys.argv[2]), sys.argv[3])
memory = bind(p.binding(FactRegistry({}, frozenset())), ObjectStore(Path(p.state["memory"])), None)
assert memory.status == "LOADED" and memory.commit_id == p.state["commit"]
print(json.dumps(p.state))
"""
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", command,
                           str(Path(__file__).resolve().parents[2] / "src"), str(ref), prefix.digest],
                          check=True, capture_output=True, text=True, cwd=tmp_path)
    assert json.loads(proc.stdout) == prefix.state


def test_wide_prefix_tamper(tmp_path: Path) -> None:
    from rsi_eda.wide.prefix import restore_prefix

    decision, pub = sample(tmp_path)
    ref = tmp_path / "prefix.json"
    pending = replace(decision.settlement, receipts=decision.settlement.receipts[:1])
    with pytest.raises(ValueError, match="settlement"):
        seal_prefix(ref, (replace(decision, settlement=pending),), pub.store, pub.policy.registry)
    assert not ref.exists()
    p = seal_prefix(ref, (decision,), pub.store, pub.policy.registry)
    with pytest.raises(FileExistsError):
        seal_prefix(ref, (decision,), pub.store, pub.policy.registry)
    with pytest.raises(ValueError, match="digest"):
        restore_prefix(ref, "0" * 64)
    snapshot = pub.store.root / "snapshots" / (p.state["snapshot"]["snapshot_id"] + ".json")
    original = snapshot.read_bytes()
    snapshot.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="snapshots/"):
        restore_prefix(ref, p.digest)
    snapshot.write_bytes(original)
    task = decision.report.tasks[0]
    task.archive.path.unlink()
    with pytest.raises(ValueError, match="archive.json"):
        restore_prefix(ref, p.digest)


@pytest.mark.parametrize("mode", ["denied", "rejected"])
def test_early_receipt_is_not_missing_evidence(tmp_path: Path, mode: str) -> None:
    decision, pub = sample(tmp_path, mode)
    assert all(r.status == mode.upper() for r in decision.settlement.receipts)
    p = seal_prefix(tmp_path / "prefix", (decision,), pub.store, pub.policy.registry)
    assert p.state["commit"] == decision.report.plan.previous.commit


def test_resealed_action_cannot_reuse_receipt(tmp_path: Path) -> None:
    decision, pub = sample(tmp_path)
    done = decision.settlement
    a, b = done.archives
    raw = json.loads(a.path.read_bytes())
    raw["action"] = {"delta": 999}
    changed = (replace(a, digest=seal(a.path, raw)), b)
    report = summarize_batch(done.plan, changed)
    queues = route_feedback(report, (), decision.queues.policy)
    unbound = replace(done, archives=changed)
    with pytest.raises(ValueError, match="binding"):
        next_batch(unbound, report, queues, decision.policy, decision.remaining)
    fake = replace(decision, settlement=unbound, report=report, queues=queues)
    with pytest.raises(ValueError, match="binding"):
        seal_prefix(tmp_path / "prefix", (fake,), pub.store, pub.policy.registry)


def test_missing_external_report(tmp_path: Path) -> None:
    from rsi_eda.wide.prefix import restore_prefix
    decision, pub = sample(tmp_path, "evidence")
    p = seal_prefix(tmp_path / "prefix", (decision,), pub.store, pub.policy.registry)
    (pub.policy.archive.root / "evidence-00009/report").unlink()
    with pytest.raises(ValueError, match="evidence-00009/report"):
        restore_prefix(p.ref, p.digest)


def test_prefix_semantic_tamper(tmp_path: Path) -> None:
    from rsi_eda.wide.prefix import restore_prefix

    decision, pub = sample(tmp_path)
    p = seal_prefix(tmp_path / "prefix", (decision,), pub.store, pub.policy.registry)
    original = json.loads(p.ref.read_bytes())

    def check(name: str, mutate: Callable[[dict[str, Any]], object]) -> None:
        variant = json.loads(json.dumps(original))
        assert callable(mutate)
        mutate(variant)
        path = tmp_path / f"{name}.json"
        path.write_bytes(json.dumps(variant, sort_keys=True, separators=(",", ":")).encode())
        digest = sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="history|policy|unbound"):
            restore_prefix(path, digest)

    check("history", lambda state: state["batches"][0]["history"].update(outcomes=[]))
    check(
        "policy",
        lambda state: (
            state["batches"][0].pop("policy"),
            state["batches"][0].update(reasons=[]),
        ),
    )
    check(
        "observations",
        lambda state: state["batches"][0]["decisions"][0].update(
            observations=["not in worker archive"],
            query="not in worker archive",
            provider_usage={"tokens": 9999},
        ),
    )


def two_batches(tmp_path: Path, *, reset: bool = False) -> tuple[WideDecision, WideDecision, Publisher]:
    from rsi_eda.memory.history import read_pointer
    from rsi_eda.wide.allocation import plan_batch
    from rsi_eda.wide.explore import CellProposals
    base, _, pub = world(tmp_path, [])
    snap = pub.request.snapshot_ref
    assert snap
    plan = replace(base, remaining=base.remaining + base.remaining)
    rows = tuple(archived(tmp_path / "first", plan, i, (stage(p.seed.task_id, 0),), snapshot_id=snap.snapshot_id)
                 for i, p in enumerate(plan.selected))
    policy = StopPolicy(3, 5, 2, REQUIRED)
    first = finish(plan, rows, pub, policy)
    assert first.open_next
    head = read_pointer(pub.store)
    cells = CellProposals(tuple(p.cell for p in plan.selected), (), plan.archive)
    counts = tuple((c.cell, len(c.families)) for c in first.report.cells)
    demands = tuple(replace(d, goal=2) for d in plan.policy.demands)
    updated = plan_batch(replace(plan.previous, commit=head.commit_id, independent=counts), cells,
                         replace(plan.policy, batch_id="next", demands=demands),
                         plan.remaining if reset else first.remaining)
    pub = replace(pub, request=replace(pub.request, expected_commit=head.commit_id))
    a, b = (p.seed.task_id for p in updated.selected)
    more = (archived(tmp_path / "next", updated, 0, (stage(a, 0),), "other", snapshot_id=head.snapshot_id),
            archived(tmp_path / "next", updated, 1,
                     (stage(b, 0, "REJECTED", reason="wrong_site"), stage(b, 1)), "other",
                     snapshot_id=head.snapshot_id))
    second = finish(updated, more, pub, policy, first.history)
    return first, second, pub


def test_prefix_keeps_history_across_batches(tmp_path: Path) -> None:
    from rsi_eda.wide.prefix import restore_prefix

    first, second, pub = two_batches(tmp_path)
    with pytest.raises(ValueError, match="history"):
        seal_prefix(tmp_path / "gap", (second,), pub.store, pub.policy.registry)
    p = seal_prefix(tmp_path / "both", (first, second), pub.store, pub.policy.registry)
    saved = restore_prefix(p.ref, p.digest).state["batches"]
    assert [b["plan"]["seeds"]["batch_id"] for b in saved] == ["batch", "next"]
    assert len(saved[1]["history"]["outcomes"]) == 4
    assert saved[0]["remaining"] == saved[1]["plan"]["remaining"]
    assert [len(t["steps"]) for t in saved[1]["tasks"]] == [1, 2]
    assert saved[1]["remaining"] == dict(generation=3, baseline=4, initial=3, candidate=4, settlement=0, api=0)


@pytest.mark.parametrize("fault", ["reset", "recredit", "overspend"])
def test_budget_continuity(tmp_path: Path, fault: str) -> None:
    first, second, pub = two_batches(tmp_path, reset=fault == "reset")
    if fault != "reset":
        amount = second.remaining.initial + (1 if fault == "recredit" else -1)
        second = replace(second, remaining=replace(second.remaining, initial=amount))
    ref = tmp_path / "bad-budget"
    with pytest.raises(ValueError, match="budget"):
        seal_prefix(ref, (first, second), pub.store, pub.policy.registry)
    assert not ref.exists()


@pytest.mark.parametrize("fault", ["unpinned", "partial", "changed", "lost_close"])
def test_l99_presealed_identity(tmp_path: Path, fault: str) -> None:
    from rsi_eda.memory.request import canonical_bytes
    from rsi_eda.wide.prefix import restore_prefix

    decision, pub = sample(tmp_path)
    done = decision.settlement
    proof, other = done.proofs
    closed = proof.path.with_suffix(".closed")
    ref = tmp_path / "prefix"
    if fault == "lost_close":
        prefix = seal_prefix(ref, (decision,), pub.store, pub.policy.registry)
        closed.unlink()
        with pytest.raises(ValueError, match="closed"):
            restore_prefix(ref, prefix.digest)
        return
    audit = pub.store.root / "audit" / "settlements" / (done.receipts[0].event_id + ".json")
    record = json.loads(proof.path.read_bytes())
    if fault == "changed":
        audit.write_bytes(audit.read_bytes() + b" ")
    else:
        if fault == "unpinned":
            del record["evidence"][str(audit)]
        else:
            data = json.loads(audit.read_bytes())
            del data["sealed_task"]["run_id"]
            audit.write_bytes(canonical_bytes(data))
            record["evidence"][str(audit)] = sha256(audit.read_bytes()).hexdigest()
        proof.path.write_bytes(canonical_bytes(record))
        new = replace(proof, digest=sha256(proof.path.read_bytes()).hexdigest())
        closed.write_bytes(canonical_bytes(dict(terminal=new.digest)))
        decision = replace(decision, settlement=replace(done, proofs=(new, other)))
    with pytest.raises(ValueError, match="audit|identity|digest"):
        seal_prefix(ref, (decision,), pub.store, pub.policy.registry)
    assert not ref.exists()


@pytest.mark.parametrize("fault", ["settlement", "generation", "decision"])
def test_visible_costs_and_decisions(tmp_path: Path, fault: str) -> None:
    plan, (b, a), pub = world(tmp_path, [])
    if fault == "decision":
        snap = pub.request.snapshot_ref
        assert snap
        a = archived(tmp_path / "pass", plan, 0, (stage(a.task_id, 0),), status="SIMULATED_PASS",
                     snapshot_id=snap.snapshot_id)
    else:
        data = json.loads(a.path.read_bytes())
        data["spent"][fault] = 0
        a = replace(a, digest=seal(a.path, data))
    result = finish(plan, (a, b), pub, StopPolicy(1, 3, 2, REQUIRED))
    if fault == "decision":
        # This synthetic candidate has a G2 result, but no associated Actor turn.
        amount = replace(result.remaining, api=1, candidate=1)
    else:
        amount = result.remaining + Funds(**{fault: 1})
    ref = tmp_path / "invalid-history"
    with pytest.raises(ValueError, match="budget|decision"):
        seal_prefix(ref, (replace(result, remaining=amount),), pub.store, pub.policy.registry)
    assert not ref.exists()
