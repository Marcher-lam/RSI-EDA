"""L23: lock the read version at start and restore it on resume."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.commit import CommitRequest, commit_decision
from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.g3 import review_claims
from rsi_eda.memory.genesis import initialize
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.learn import Claim, Proposal
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import (
    canonical_bytes,
    canonical_digest,
    identify_request,
)
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    revision_to_json,
    validate_revision,
)
from rsi_eda.memory.snapshot import Snapshot, SnapshotRef, verify_snapshot
from rsi_eda.memory.view import FrozenView, ViewPolicy, export_view
from rsi_eda.memory.writer import WriterPolicy

PUBLISHER = "runtime-publisher"
POLICY = WriterPolicy(registered=(PUBLISHER,), lock_timeout_ms=100)


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "gte"),
                source="measure",
                scope="interval",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _revision(
    experience_id: str,
    *,
    claim: str = "经验命题",
    evidence_refs: tuple[str, ...] = ("evidence-00001",),
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": 1,
        "previous_revision": None,
        "status": "recommended",
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "dbu"}
            ],
        },
        "guidance": {
            "claim": claim,
            "procedure": ["查询有效边"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": list(evidence_refs),
        "change_reason": "新增经验",
    }
    return validate_revision(entry, _registry())


def _fact(evidence_id: str) -> EvidenceFact:
    return EvidenceFact(
        evidence_id=evidence_id,
        run_id="run-0001",
        task_id="task-0001",
        revision=1,
        attempt_id=1,
        outcome="succeeded",
        hard_status="PASSED",
        action="retreat_right_edge",
        interval=(0, 18),
        unit="dbu",
        rule_bundle="asap7-config-a",
    )


def _review(*facts: EvidenceFact) -> EvidenceReview:
    return EvidenceReview(facts=facts, problems=(), publishable=bool(facts))


def _publish(
    store: ObjectStore,
    *,
    parent: str,
    experience_id: str,
    claim: str,
    event_id: str,
    evidence: EvidenceReview,
) -> str:
    revision = _revision(experience_id, claim=claim)
    proposal = Proposal(
        admitted=True,
        operation="add",
        reason="新增经验",
        task_id=f"task-{event_id}",
        run_id="run-1",
        revision=1,
        scope="same_net_overlapping_metal",
        prohibitions=(),
        recheck=("目标间距",),
        citations=("evidence-00001",),
        claims=(
            Claim(
                text=claim,
                kind="positive",
                scope="same_net_overlapping_metal",
            ),
        ),
        calls=1,
        budget=1,
        view_id="view-001",
    )
    decision = review_claims(proposal, evidence, None)
    assert decision.outcome == "publish"
    identity = identify_request(event_id, proposal, parent, evidence)
    request = CommitRequest(
        identity=identity,
        publisher=PUBLISHER,
        policy=POLICY,
        registry=_registry(),
        proposal=proposal,
        evidence=evidence,
        revision=revision,
        candidate_digest=sha256(revision_to_bytes(revision)).hexdigest(),
    )
    settlement = commit_decision(store, request, parent, decision)
    assert settlement.status == "PUBLISHED"
    assert settlement.commit_id is not None
    return settlement.commit_id


def _write_view(root: Path, view: FrozenView) -> str:
    payload = canonical_bytes(view)
    directory = root / "views"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{view.view_id}.json").write_bytes(payload)
    return sha256(payload).hexdigest()


def _evaluation_request(
    view: FrozenView,
    view_sha: str | None,
    *,
    snapshot: Snapshot,
    commit_id: str | None,
    allow_empty_fallback: bool = False,
) -> BindingRequest:
    return BindingRequest(
        mode="evaluation",
        registry=_registry(),
        retrieval_strategy="rank-v1",
        snapshot_ref=SnapshotRef(snapshot.snapshot_id, snapshot.sha256),
        expected_commit=commit_id,
        view_id=view.view_id,
        view_sha256=view_sha,
        allow_empty_fallback=allow_empty_fallback,
    )


def _evaluation_setup(
    tmp_path: Path,
) -> tuple[Path, ObjectStore, Snapshot, FrozenView, str, str, EvidenceReview]:
    root = tmp_path / "memory"
    genesis = initialize(root, PUBLISHER, _registry())
    store = ObjectStore(root)
    evidence = _review(_fact("evidence-00001"))
    commit = _publish(
        store,
        parent=genesis.genesis_commit_id,
        experience_id="exp-000001",
        claim="第一条经验",
        event_id="event-0001",
        evidence=evidence,
    )
    pointer = read_pointer(store)
    snapshot = verify_snapshot(
        store, SnapshotRef(pointer.snapshot_id, pointer.sha256), _registry()
    )
    view = export_view(
        snapshot,
        ViewPolicy(kind="text", permitted_statuses=("recommended",)),
        evidence,
    )
    view_sha = _write_view(root, view)
    return root, store, snapshot, view, view_sha, commit, evidence


def test_restore_original(tmp_path: Path) -> None:
    root, store, snapshot, view, view_sha, first_commit, evidence = (
        _evaluation_setup(tmp_path)
    )
    request = _evaluation_request(
        view, view_sha, snapshot=snapshot, commit_id=first_commit
    )

    original = bind(request, store, None)

    assert original.status == "LOADED"
    assert original.commit_id == first_commit
    assert original.snapshot_id == snapshot.snapshot_id
    assert original.snapshot_sha256 == snapshot.sha256
    assert original.view_id == view.view_id
    assert original.view_sha256 == view_sha
    assert original.retrieval_strategy == "rank-v1"
    assert [entry.experience_id for entry in original.entries] == ["exp-000001"]
    assert original.reason == ""

    _publish(
        store,
        parent=first_commit,
        experience_id="exp-000002",
        claim="第二条经验",
        event_id="event-0002",
        evidence=evidence,
    )
    assert read_pointer(store).commit_id != first_commit

    restarted = ObjectStore(root)
    (root / "current.json").rename(root / "current.json.offline")
    restored = bind(request, restarted, original)
    (root / "current.json.offline").rename(root / "current.json")

    assert restored.status == "LOADED"
    assert restored.commit_id == original.commit_id
    assert restored.snapshot_id == original.snapshot_id
    assert restored.snapshot_sha256 == original.snapshot_sha256
    assert restored.view_id == original.view_id
    assert restored.view_sha256 == original.view_sha256
    assert restored.retrieval_strategy == original.retrieval_strategy
    assert restored.entries == original.entries
    assert restored == original


def test_explicit_empty_view(tmp_path: Path) -> None:
    root, store, snapshot, _, _, commit, evidence = _evaluation_setup(tmp_path)
    empty_view = export_view(snapshot, ViewPolicy(kind="empty"), evidence)
    empty_sha = _write_view(root, empty_view)
    request = _evaluation_request(
        empty_view, empty_sha, snapshot=snapshot, commit_id=commit
    )

    bound = bind(request, store, None)

    assert bound.status == "LOADED"
    assert bound.entries == ()
    assert bound.view_id == empty_view.view_id
    assert bound.reason == ""


def _retag_view(view: FrozenView, entries: tuple[Revision, ...]) -> FrozenView:
    permitted = tuple((entry.experience_id, entry.revision) for entry in entries)
    visible = canonical_digest([revision_to_json(entry) for entry in entries])
    excluded = canonical_digest(
        [
            [item.experience_id, item.revision, item.reason]
            for item in view.excluded
        ]
    )
    view_id = canonical_digest(
        {
            "kind": view.kind,
            "snapshot_id": view.source_snapshot_id,
            "snapshot_sha256": view.source_snapshot_sha256,
            "policy_version": view.policy_version,
            "permitted_revisions": [
                [experience_id, revision]
                for experience_id, revision in permitted
            ],
            "visible_sha256": visible,
            "skill_whitelist": list(view.skill_whitelist),
            "excluded_sha256": excluded,
        }
    )
    return replace(
        view,
        view_id=view_id,
        permitted_revisions=permitted,
        entries=entries,
        visible_sha256=visible,
    )


@pytest.mark.parametrize(
    ("case", "keyword"),
    [
        ("swapped-view-bytes", "view digest"),
        ("swapped-view-same-id", "view digest"),
        ("internally-inconsistent-view", "verification failed"),
        ("forged-view-members", "snapshot"),
        ("swapped-snapshot-manifest", "sha256 mismatch"),
        ("missing-expected-view-digest", "expected view digest"),
        ("missing-expected-commit", "expected commit"),
        ("no-empty-fallback", "view not readable"),
        ("restore-swapped-view", "view digest"),
    ],
)
def test_swapped_view(tmp_path: Path, case: str, keyword: str) -> None:
    root, store, snapshot, view, view_sha, commit, _ = _evaluation_setup(tmp_path)
    request = _evaluation_request(
        view, view_sha, snapshot=snapshot, commit_id=commit
    )
    view_file = root / "views" / f"{view.view_id}.json"

    if case == "swapped-view-bytes":
        view_file.write_bytes(view_file.read_bytes() + b" ")
        result = bind(request, store, None)
    elif case == "swapped-view-same-id":
        swapped = replace(view, entries=())
        view_file.write_bytes(canonical_bytes(swapped))
        result = bind(request, store, None)
    elif case == "forged-view-members":
        entry = view.entries[0]
        changed = replace(
            entry,
            guidance=replace(entry.guidance, claim="不在快照中"),
        )
        forged = _retag_view(view, (changed,))
        payload = canonical_bytes(forged)
        (root / "views" / f"{forged.view_id}.json").write_bytes(payload)
        request = _evaluation_request(
            forged,
            sha256(payload).hexdigest(),
            snapshot=snapshot,
            commit_id=commit,
        )
        result = bind(request, store, None)
    elif case == "internally-inconsistent-view":
        swapped = replace(view, entries=())
        payload = canonical_bytes(swapped)
        view_file.write_bytes(payload)
        request = _evaluation_request(
            view,
            sha256(payload).hexdigest(),
            snapshot=snapshot,
            commit_id=commit,
        )
        result = bind(request, store, None)
    elif case == "swapped-snapshot-manifest":
        path = root / "snapshots" / f"{snapshot.snapshot_id}.json"
        path.write_bytes(path.read_bytes() + b" ")
        result = bind(request, store, None)
    elif case == "missing-expected-view-digest":
        request = _evaluation_request(
            view, None, snapshot=snapshot, commit_id=commit
        )
        result = bind(request, store, None)
    elif case == "missing-expected-commit":
        request = _evaluation_request(
            view, view_sha, snapshot=snapshot, commit_id=None
        )
        result = bind(request, store, None)
    elif case == "no-empty-fallback":
        view_file.unlink()
        request = _evaluation_request(
            view,
            view_sha,
            snapshot=snapshot,
            commit_id=commit,
            allow_empty_fallback=True,
        )
        result = bind(request, store, None)
    else:
        original = bind(request, store, None)
        assert original.status == "LOADED"
        view_file.write_bytes(view_file.read_bytes() + b" ")
        result = bind(request, store, original)

    assert result.status == "INVALID"
    assert keyword in result.reason
    assert result.entries == ()


def test_repair_binding(tmp_path: Path) -> None:
    root, store, snapshot, _, _, commit, evidence = _evaluation_setup(tmp_path)
    repair_request = BindingRequest(
        mode="repair",
        registry=_registry(),
        retrieval_strategy="rank-v1",
    )

    bound = bind(repair_request, store, None)

    assert bound.status == "LOADED"
    assert bound.commit_id == commit
    assert bound.snapshot_id == snapshot.snapshot_id
    assert bound.view_id is None
    assert [entry.experience_id for entry in bound.entries] == ["exp-000001"]

    pinned = bind(
        BindingRequest(
            mode="repair",
            registry=_registry(),
            snapshot_ref=SnapshotRef(snapshot.snapshot_id, snapshot.sha256),
        ),
        store,
        None,
    )
    assert pinned.status == "LOADED"
    assert pinned.snapshot_id == snapshot.snapshot_id
    assert pinned.commit_id is None

    _publish(
        store,
        parent=commit,
        experience_id="exp-000002",
        claim="第二条经验",
        event_id="event-0002",
        evidence=evidence,
    )
    (root / "current.json").rename(root / "current.json.offline")
    strict = bind(repair_request, store, None)
    (root / "current.json.offline").rename(root / "current.json")
    assert strict.status == "INVALID"
    assert strict.entries == ()

    (root / "current.json").rename(root / "current.json.offline")
    degraded = bind(
        BindingRequest(
            mode="repair",
            registry=_registry(),
            allow_empty_fallback=True,
        ),
        store,
        None,
    )
    (root / "current.json.offline").rename(root / "current.json")
    assert degraded.status == "DEGRADED"
    assert degraded.entries == ()
    assert degraded.reason

    restored = bind(
        BindingRequest(
            mode="repair",
            registry=_registry(),
            allow_empty_fallback=True,
        ),
        store,
        degraded,
    )
    assert restored == degraded
