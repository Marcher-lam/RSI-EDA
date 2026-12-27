"""Synthetic L04 approvals exist only inside this test's private Memory world."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.drs.admission import admit_pair
from rsi_eda.drs.derive import Baseline, derive_arms
from rsi_eda.drs.intervention import Intervention, apply_pair
from rsi_eda.drs.protocol import Ledger, Policy, register_pair
from rsi_eda.drs.selection import Budget, Branch, Claim, select_claim
from rsi_eda.drs.settlement import Experiment, fork_controlled, settle_experiment
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import LearningPermit, SealedSource
from rsi_eda.memory.evidence import ArtifactRef, EvidenceArchive, EvidenceRecord
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.learn import Claim as Lesson, LearnBinding, ProposerDecision, SealedTask, propose
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry, FactSpec, Guidance, Match, Observation, Revision
from rsi_eda.memory.settlement import SettlementPolicy, SettlementProposal, settle_one
from rsi_eda.wide.prefix import Prefix
from rsi_eda.wide.run import run_wide
from wide.test_run import recording, recorded as wide_record, digest
from .test_derive import design, scene
from .test_intervention import POINTS, recorded

TEXT = "translate clears spacing without new VIA"
EXP = "exp-000001"
REFS = ("evidence-00002", "evidence-00003")


def fixture_record(archive: EvidenceArchive, ref: str, task: str, run: str,
                   artifacts: tuple[bytes, bytes, bytes], outcome: str, approved: bool) -> None:
    data = dict(zip(("input", "candidate", "report"), artifacts, strict=True))
    a, b, c = (ArtifactRef(name, sha256(raw).hexdigest()) for name, raw in data.items())
    record = EvidenceRecord(ref, run, task, 0, 0, "drs", "development", approved, True,
                            a, b, c, "controlled", "translate_x", (0, 10), "dbu", "PASSED", outcome)
    archive.seal(record, data)


def seeded(root: Path) -> tuple[Prefix, Branch, SettlementPolicy, Revision]:
    batch, store, base = recording(root)
    registry = FactRegistry({"margin": FactSpec("margin", "int", "dbu", ("gte", "lte"),
                                                 "measure", "interval")}, frozenset({"controlled"}))
    refs = ("evidence-00001",)
    policy = replace(base, registry=registry, archive=EvidenceArchive(root / "controlled-fixtures"),
                     permits=base.permits + tuple(LearningPermit(key, ("learn", "selection"), True)
                                                  for key in ("seed", "p1", "dev", *refs, *REFS)))
    fixture_record(policy.archive, refs[0], "seed", "controlled-seed",
                   (b"controlled input", b"controlled candidate", b"controlled report"), "succeeded", True)
    old = Revision(1, EXP, 1, None, "recommended",
                   Match("controlled", "spacing", "via", (Observation("margin", "gte", 2, "dbu"),
                                                          Observation("margin", "lte", 8, "dbu"))),
                   Guidance(TEXT, ("translate_x",), ("SPACE", "VIA")), (), refs, "controlled seed")
    opening = bind(BindingRequest("repair", registry), store, None)
    seed = SealedTask("seed", "controlled-seed", 0, "drs", "development", True, "succeeded",
                      ("fixture",), ("translate_x",), refs, "via", (), ("VIA",))
    view = LearnBinding("seed", 0, "drs", "development", "controlled", ())
    proposal = propose(view, seed, lambda _: ProposerDecision("add", "seed", refs, (Lesson(TEXT),)), 1)
    assert settle_one(opening, seed, SettlementProposal(proposal, old), store, policy).status == "PUBLISHED"
    pointer = read_pointer(store)
    plan = replace(batch.plan, previous=replace(batch.plan.previous, commit=pointer.commit_id,
                                                snapshot_digest=pointer.sha256))
    folder = root / "seeded"
    folder.mkdir()
    (folder / "proposal.json").write_bytes((root / "proposal.json").read_bytes())
    tasks = tuple(wide_record(folder, plan, i, pointer.snapshot_id) for i in range(2))
    batch = replace(batch, plan=plan, tasks=tasks)
    replay = run_wide(batch, store, policy=policy, output=root / "offline",
                      workers=1, expected_digest=digest(batch))
    p = replay.prefix
    claim = Claim("via", "anomaly", SealedSource("dev", "repair", "development", True),
                  TEXT, EXP, 1, ("observation",))
    narrow = replace(old.match, required_observations=(Observation("margin", "gte", 6, "dbu"),
                                                       old.match.required_observations[1]))
    revision = replace(old, revision=2, previous_revision=1, match=narrow,
                       change_reason="controlled counterexample", evidence_refs=REFS)
    return p, Branch(p.digest, (claim,), policy.permits), policy, revision


def approve_fixture(policy: SettlementPolicy, experiment: Experiment, approved: bool = True) -> None:
    for ref, start, end in zip(REFS, experiment.admission.starts, experiment.evidence.ends, strict=True):
        fixture_record(policy.archive, ref, "p1", experiment.plan.identity,
                       (start.report.gds.path.read_bytes(), end.report.gds.path.read_bytes(),
                        end.report.report.read_bytes()),
                       "succeeded" if end.verdict.advance else "failed", approved)


def world(root: Path, approved: bool = True) -> tuple[Binding, Experiment, ObjectStore, SettlementPolicy, Revision]:
    prefix, branch, policy, revision = seeded(root)
    ledger = Ledger(4)
    plan = register_pair(select_claim(prefix, branch, Budget(4)), design(), Policy(), ledger)
    runtime = Intervention(root, recorded, POINTS)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    admission = admit_pair(plan, pair, runtime, ledger)
    proof = apply_pair(plan, admission, runtime, ledger)
    experiment = Experiment(plan, admission, proof, REFS)
    approve_fixture(policy, experiment, approved)
    store = fork_controlled(prefix, root / "drs-private", policy.registry)
    binding = bind(prefix.binding(policy.registry), store, None)
    return binding, experiment, store, policy, revision


def test_drs_duplicate_evidence(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    first = settle_experiment(old, exp, store, policy, rev)
    pointer = read_pointer(store)
    second = settle_experiment(old, replace(exp, refs=(*reversed(REFS), REFS[0])), store, policy, rev)
    assert first.status == "PUBLISHED" and first.commit_id == pointer.commit_id
    assert second.event_id == first.event_id and second.replayed and read_pointer(store) == pointer
    assert len(list((store.root / "audit" / "drs").glob("*.json"))) == 1
    from rsi_eda.drs.settlement import next_binding

    current = next_binding(first, store, policy, exp)
    assert current and next_binding(second, store, policy, exp) == current
    assert next_binding(replace(second, base_commit="unrelated"), store, policy, exp) is None


def test_controlled_recording_alone_is_not_approved(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path, approved=False)
    pointer = read_pointer(store)
    with pytest.raises(ValueError):
        settle_experiment(old, exp, store, policy, rev)
    assert read_pointer(store) == pointer


def test_drs_publish_barrier(tmp_path: Path) -> None:
    from rsi_eda.drs.settlement import next_binding
    from rsi_eda.memory.writer import acquire_writer

    old, exp, store, policy, rev = world(tmp_path)
    lease = acquire_writer(store.root, policy.publisher, policy.writer)
    try:
        pending = settle_experiment(old, exp, store, policy, rev)
        assert pending.status in ("BUSY", "DEFERRED")
        for status in ("BUSY", "DEFERRED"):
            assert next_binding(replace(pending, status=status), store, policy, exp) is None
    finally:
        lease.release()
    done = settle_experiment(old, exp, store, policy, rev)
    current = next_binding(done, store, policy, exp)
    assert current and current.commit_id == done.commit_id and current.entries == (rev,)
    assert done.event_id == pending.event_id
    assert next_binding(replace(done, event_id="wrong"), store, policy, exp) is None


def test_retry_cannot_rewrite_learn_reason(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    first = settle_experiment(old, exp, store, policy, rev)
    with pytest.raises(ValueError, match="changed experiment"):
        settle_experiment(old, exp, store, policy, replace(rev, change_reason="changed"))
    assert read_pointer(store).commit_id == first.commit_id


def test_drs_audit_is_private(tmp_path: Path) -> None:
    from rsi_eda.memory.objects import ObjectPathError

    old, exp, store, policy, rev = world(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    folder = store.root / "audit"
    folder.mkdir(exist_ok=True)
    (folder / "drs").symlink_to(other, target_is_directory=True)
    with pytest.raises(ObjectPathError):
        settle_experiment(old, exp, store, policy, rev)
    assert not list(other.iterdir())


def test_drs_publication_must_match_experiment(tmp_path: Path) -> None:
    from rsi_eda.drs.settlement import next_binding

    old, exp, store, policy, rev = world(tmp_path)
    first = settle_experiment(old, exp, store, policy, rev)
    other = replace(exp, plan=replace(exp.plan, identity="wrong"))
    assert next_binding(first, store, policy, other) is None
    altered = replace(scene(), features=tuple(
        replace(f, points=tuple((x + 1, y) for x, y in f.points))
        if f.role == "blocker" else f for f in scene().features))
    ledger = Ledger(4)
    plan = register_pair(exp.plan.selection, exp.plan.design, Policy(), ledger)
    runtime = Intervention(tmp_path / "alternate", recorded, POINTS)
    admission = admit_pair(plan, derive_arms(plan, Baseline("via-family", altered)), runtime, ledger)
    proof = apply_pair(plan, admission, runtime, ledger)
    variant = Experiment(plan, admission, proof, exp.refs)
    assert next_binding(first, store, policy, variant) is None


def test_publication_binds_initial_reports_and_read_only_audits(tmp_path: Path) -> None:
    import json
    import shutil
    from rsi_eda.drs.admission import Event
    from rsi_eda.drs.settlement import next_binding
    from rsi_eda.physical.full_drc import Marker

    old, exp, store, policy, rev = world(tmp_path)
    shutil.copytree(store.root, tmp_path / "other-fork")
    done = settle_experiment(old, exp, store, policy, rev)
    pointer = read_pointer(store)

    def alternate(event: Event) -> tuple[Marker, ...]:
        rows = recorded(event)
        if event.stage == "initial":
            return tuple(replace(m, key="other") for m in rows)
        return rows

    ledger = Ledger(4)
    plan = register_pair(exp.plan.selection, exp.plan.design, Policy(), ledger)
    runtime = Intervention(tmp_path / "initial-only", alternate, POINTS)
    admission = admit_pair(plan, derive_arms(plan, exp.admission.scenes.baseline), runtime, ledger)
    proof = apply_pair(plan, admission, runtime, ledger)
    assert [e.report.report_sha256 for e in proof.ends] == [e.report.report_sha256 for e in exp.evidence.ends]
    assert next_binding(done, store, policy, Experiment(plan, admission, proof, exp.refs)) is None

    drs, = (store.root / "audit" / "drs").glob("*.json")
    saved = drs.read_bytes()
    drs.write_bytes(b"[]")
    assert next_binding(done, store, policy, exp) is None
    assert drs.read_bytes() == b"[]"
    drs.write_bytes(saved)
    assert next_binding(done, store, policy, exp) is not None
    audit = store.root / "audit" / "settlements" / f"{done.event_id}.json"
    altered = json.loads(audit.read_bytes())
    altered["g3"]["publishable"] = False
    audit.write_text(json.dumps(altered))
    assert next_binding(done, store, policy, exp) is None
    assert read_pointer(store) == pointer

    # The two ledgers are private forks of the very same opening. Neither audit
    # path alone is a trust anchor if both can be replaced after publication.
    variant = Experiment(plan, admission, proof, exp.refs)
    alternate_store = ObjectStore(tmp_path / "other-fork")
    alternate_receipt = settle_experiment(old, variant, alternate_store, policy, rev)
    assert alternate_receipt.status == "PUBLISHED"
    drs, = (alternate_store.root / "audit" / "drs").glob("*.json")
    alternate_audit = alternate_store.root / "audit" / "settlements" / f"{alternate_receipt.event_id}.json"
    (store.root / "audit" / "drs" / drs.name).write_bytes(drs.read_bytes())
    audit.write_bytes(alternate_audit.read_bytes())
    assert next_binding(done, store, policy, variant) is None
    assert alternate_receipt.request_digest != done.request_digest


def test_released_binding_still_requires_the_approved_artifacts(tmp_path: Path) -> None:
    from rsi_eda.drs.settlement import next_binding

    old, exp, store, policy, rev = world(tmp_path)
    done = settle_experiment(old, exp, store, policy, rev)
    repeated = replace(exp, refs=tuple(reversed(REFS)) + REFS)
    assert next_binding(done, store, policy, repeated) is not None
    denied = replace(policy, permits=tuple(p for p in policy.permits if p.seal_id != "dev"))
    assert next_binding(done, store, denied, exp) is None
    artifact = tmp_path / "controlled-fixtures" / REFS[0] / "report"
    assert artifact.is_file()
    artifact.write_bytes(b"swapped")
    assert next_binding(done, store, policy, exp) is None
    assert read_pointer(store).commit_id == done.commit_id


@pytest.mark.parametrize("mutation", ["reject", "no-revision"])
def test_replay_requires_an_approved_proposal_and_revision(tmp_path: Path, mutation: str) -> None:
    import json
    from rsi_eda.drs.settlement import next_binding

    old, exp, store, policy, rev = world(tmp_path)
    done = settle_experiment(old, exp, store, policy, rev)
    audit = store.root / "audit" / "settlements" / f"{done.event_id}.json"
    altered = json.loads(audit.read_bytes())
    if mutation == "reject":
        altered["proposal"]["admitted"] = False
        altered["g3"].update(outcome="reject", publishable=False)
    else:
        altered["revision"] = None
    audit.write_text(json.dumps(altered))
    assert next_binding(done, store, policy, exp) is None
    assert read_pointer(store).commit_id == done.commit_id
