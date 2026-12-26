import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.memory.evidence import ArtifactRef, EvidenceRecord
from rsi_eda.memory.learn import ProposerDecision
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.coverage import summarize_batch
from rsi_eda.wide.feedback import Policy, route_feedback
from rsi_eda.wide.prefix import seal_prefix
from rsi_eda.wide.settlement import BatchLedger, Publisher, settle_batch
from rsi_eda.wide.stopping import Progress, StopPolicy, WideDecision, next_batch
from rsi_eda.wide.workers import TaskArchive
from .test_coverage import seal
from .test_settlement import world
from .test_stopping import REQUIRED


def sample(root: Path, mode: str = "normal") -> tuple[WideDecision, Publisher]:
    plan, archives, pub = world(root, [])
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
        placement.update(split="development", key={"digest": data["steps"][0]["signature"]},
                         sample={"scene": {"role": task.task_id, "bounds": [0, 0, 4, 8]}})
        data["artifacts"][str(source)] = seal(source, initial)
        enriched.append(replace(task, digest=seal(task.path, data)))
    settled = settle_batch(plan, tuple(enriched), pub, BatchLedger())
    report = summarize_batch(plan, tuple(enriched))
    feedback = route_feedback(report, (), Policy(2, 2))
    return next_batch(settled, report, feedback, policy, REQUIRED, history)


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
    fake = next_batch(replace(done, archives=changed), report, queues, decision.policy, REQUIRED)
    with pytest.raises(ValueError, match="binding"):
        seal_prefix(tmp_path / "prefix", (fake,), pub.store, pub.policy.registry)


def test_missing_external_report(tmp_path: Path) -> None:
    from rsi_eda.wide.prefix import restore_prefix
    decision, pub = sample(tmp_path, "evidence")
    p = seal_prefix(tmp_path / "prefix", (decision,), pub.store, pub.policy.registry)
    (pub.policy.archive.root / "evidence-00009/report").unlink()
    with pytest.raises(ValueError, match="evidence-00009/report"):
        restore_prefix(p.ref, p.digest)


def test_prefix_keeps_history_across_batches(tmp_path: Path) -> None:
    from rsi_eda.memory.history import read_pointer
    from rsi_eda.wide.allocation import plan_batch
    from rsi_eda.wide.explore import CellProposals
    from rsi_eda.wide.prefix import restore_prefix
    from .test_coverage import archived, stage

    plan, rows, pub = world(tmp_path, [])
    policy = StopPolicy(3, 5, 2, REQUIRED)
    first = finish(plan, rows, pub, policy)
    assert first.open_next
    head = read_pointer(pub.store)
    cells = CellProposals(tuple(p.cell for p in plan.selected), (), plan.archive)
    updated = plan_batch(replace(plan.previous, commit=head.commit_id), cells,
                         replace(plan.policy, batch_id="next"), plan.remaining)
    pub = replace(pub, request=replace(pub.request, expected_commit=head.commit_id))
    more = tuple(archived(tmp_path / "next", updated, i, (stage(p.seed.task_id, 0),),
                          snapshot_id=head.snapshot_id) for i, p in enumerate(updated.selected))
    second = finish(updated, more, pub, policy, first.history)
    with pytest.raises(ValueError, match="history"):
        seal_prefix(tmp_path / "gap", (second,), pub.store, pub.policy.registry)
    p = seal_prefix(tmp_path / "both", (first, second), pub.store, pub.policy.registry)
    saved = restore_prefix(p.ref, p.digest).state["batches"]
    assert [b["plan"]["seeds"]["batch_id"] for b in saved] == ["batch", "next"]
    assert len(saved[1]["history"]["outcomes"]) == 4
