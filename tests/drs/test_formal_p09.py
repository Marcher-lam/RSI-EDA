"""Formal P09 old/new binding retrieval, isolation, rescore and Learn/G3 offline."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import pytest

from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import FormalVerdict
from rsi_eda.drs.formal_run import run_formal_drs
from rsi_eda.drs.formal_runtime import FormalStageResult
from rsi_eda.drs.formal_settlement import FormalLearn, settle_formal
from rsi_eda.drs.formal_source import registration_digest
from rsi_eda.drs.formal_validation import (
    FixedFormalRetrieval,
    FormalIndependentCase,
    FormalP09Plan,
    FormalRetrievalQuery,
    FormalScope,
    FormalSnapshotPin,
    IndependentRow,
    MemoryFormalRetrieval,
    RescoreRequest,
    RescoreResult,
    check_formal_independent,
    formal_scope,
)
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.eligibility import SealedSource
from rsi_eda.memory.evidence import EvidenceArchive
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import Revision
from rsi_eda.memory.snapshot import SnapshotRef
from .test_formal_p99 import (
    _ARTIFACTS,
    _SeededFormal,
    _booking,
    _seeded_formal,
    _validation,
)

EVIDENCE = "e" * 64


@dataclass(frozen=True)
class P09World:
    seeded: _SeededFormal
    result: Any
    old_binding: Binding
    new_binding: Binding
    query: FormalRetrievalQuery
    scope: FormalScope
    reg_digest: str
    source_memory: Path
    private_memory: Path


def _p09_world(root: Path) -> P09World:
    root.mkdir(parents=True, exist_ok=True)
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    source_memory = Path(str(world.prefix.prefix.state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    reg_digest = registration_digest(world.registration)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=world.freeze, learn=world.learn,
        validation=_validation(reg_digest), published=("evt-1",))
    assert result.published and result.receipt is not None
    private_memory = world.output / "memory"
    new_pointer = read_pointer(ObjectStore(private_memory))
    registry = world.learn.policy.registry
    old_pin = FormalSnapshotPin(
        source_memory, old_pointer.commit_id, old_pointer.snapshot_id,
        old_pointer.sha256, registry)
    new_pin = FormalSnapshotPin(
        private_memory, new_pointer.commit_id, new_pointer.snapshot_id,
        new_pointer.sha256, registry)
    query = FormalRetrievalQuery(old_pin, new_pin)
    scope = formal_scope(world.claim, world.design)
    old_binding, new_binding = MemoryFormalRetrieval().bind(query)
    assert old_binding.status == "LOADED" and new_binding.status == "LOADED"
    return P09World(world, result, old_binding, new_binding, query, scope,
                    reg_digest, source_memory, private_memory)


def _case(name: str, margin: int | None, retain: bool, *,
          registration: str, family: str | None = None,
          required: tuple[str, ...] = ("margin",),
          observations: tuple[str, ...] = ("margin",),
          aliases: tuple[str, ...] = (),
          near: tuple[str, ...] = (),
          material_id: str | None = None,
          source: SealedSource | None = None,
          evidence: str = EVIDENCE) -> FormalIndependentCase:
    parent = canonical_digest(("case-parent", name))
    report = canonical_digest(("case-report", name))
    target = Target(parent, report, 1, "target", (0, 10), "SPACE")
    values: dict[str, int] = {} if margin is None else {"margin": margin}
    facts = LocalFacts(
        revision=1, parent_digest=parent, report_digest=report,
        rule_bundle="controlled", rule_id="SPACE", dbu=1000,
        registered_dbu={"controlled": 1000}, compatible_bundles=frozenset(),
        source_permitted=True, physical_relation="spacing", topology="via",
        target_net="b", contributors=(), protected=False,
        remote_protected=False, placements_modifiable=True, values=values)
    seal = source if source is not None else SealedSource(
        f"seal-{name}", "acceptance", "acceptance", True, reserved=True)
    return FormalIndependentCase(
        name=name, retain=retain,
        family=family if family is not None else f"fam-{name}",
        target=target, facts=facts, source=seal, registration=registration,
        evidence_digest=evidence, required_observations=required,
        observations=observations, aliases=aliases, near_duplicates=near,
        material_id=(material_id if material_id is not None
                     else canonical_digest(("material", name))),
        artifact_digest=canonical_digest(("artifact", name)))


def _plan(world: P09World, cases: tuple[FormalIndependentCase, ...], *,
          retrieval: Any = None, rescorer: Any = None,
          evidence: str = EVIDENCE, touched_identities: tuple[str, ...] = (),
          permits: tuple[Any, ...] = ()) -> FormalP09Plan:
    return FormalP09Plan(
        scope=world.scope, query=world.query,
        retrieval=retrieval if retrieval is not None
        else MemoryFormalRetrieval(),
        cases=cases, frozen_evidence=evidence,
        touched_identities=touched_identities, permits=tuple(permits),
        rescorer=rescorer)


def _check(world: P09World, plan: FormalP09Plan, *,
           published: tuple[str, ...] = ("evt-1",),
           touched_families: tuple[str, ...] = ("devfam",),
           frozen_digest: str | None = None, rescore: Any = None) -> Any:
    return check_formal_independent(
        plan, registration_digest=world.reg_digest,
        frozen_digest=(world.reg_digest if frozen_digest is None
                       else frozen_digest),
        published=published, touched_families=touched_families, rescore=rescore)


def _synthetic_query_bindings(world: _SeededFormal
                              ) -> tuple[FormalRetrievalQuery, FixedFormalRetrieval]:
    source_memory = Path(str(world.prefix.prefix.state["memory"]))
    old_pointer = read_pointer(ObjectStore(source_memory))
    request = BindingRequest(
        "repair", world.learn.policy.registry,
        snapshot_ref=SnapshotRef(old_pointer.snapshot_id, old_pointer.sha256),
        expected_commit=old_pointer.commit_id)
    old_binding = bind(request, ObjectStore(source_memory), None)
    assert old_binding.status == "LOADED"
    scope = formal_scope(world.claim, world.design)
    old_entry = next(
        entry for entry in old_binding.entries
        if entry.experience_id == scope.experience_id
        and entry.revision == scope.old_revision)
    new_entry = replace(
        old_entry, revision=scope.new_revision,
        previous_revision=scope.old_revision,
        match=replace(old_entry.match,
                      required_observations=scope.new_observations))
    new_commit = canonical_digest(("formal-p09-new-commit",
                                   old_pointer.commit_id, scope.new_revision))
    new_snapshot_id = canonical_digest(("formal-p09-new-snapshot",
                                        old_pointer.sha256, scope.new_revision))
    new_snapshot_sha = canonical_digest(("formal-p09-new-sha", new_snapshot_id))
    new_binding = Binding(
        "repair", new_commit, new_snapshot_id, new_snapshot_sha, None, None,
        "rank-v1", (new_entry,), "LOADED", "")
    old_commit = old_binding.commit_id or ""
    old_snapshot_id = old_binding.snapshot_id or ""
    old_snapshot_sha = old_binding.snapshot_sha256 or ""
    assert old_commit and old_snapshot_id and old_snapshot_sha
    old_pin = FormalSnapshotPin(
        source_memory, old_commit, old_snapshot_id, old_snapshot_sha,
        world.learn.policy.registry)
    new_pin = FormalSnapshotPin(
        source_memory, new_commit, new_snapshot_id, new_snapshot_sha,
        world.learn.policy.registry)
    return (FormalRetrievalQuery(old_pin, new_pin),
            FixedFormalRetrieval(old_binding, new_binding))


def test_formal_p09_real_retrieval_old_new_hits_and_exclusions(
        tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    plan = _plan(world, (hold, excluded))
    check = _check(world, plan)
    assert check.passed and check.rescore == "not_applicable"
    assert check.rescore_audit == ""
    assert [row.keep for row in check.rows] == [True, False]
    assert [row.hit for row in check.rows] == [True, True]
    assert [row.excluded for row in check.rows] == [False, True]
    assert all(row.reason == "" for row in check.rows)
    fixed = FixedFormalRetrieval(world.old_binding, world.new_binding)
    plan_fixed = _plan(world, (hold, excluded), retrieval=fixed)
    check_fixed = _check(world, plan_fixed)
    assert check_fixed.passed and fixed.queries == [world.query]
    wrong_pin = replace(world.query.new, commit_id="0" * 64)
    check_wrong = _check(world, replace(plan, query=FormalRetrievalQuery(
        world.query.old, wrong_pin)))
    assert not check_wrong.passed
    assert all(row.reason == "scope not reproduced" for row in check_wrong.rows)
    changed = replace(
        world.new_binding,
        entries=tuple(
            replace(entry, guidance=replace(entry.guidance, claim="unrelated"))
            if entry.revision == world.scope.new_revision else entry
            for entry in world.new_binding.entries))
    altered = _plan(world, (hold, excluded),
                    retrieval=FixedFormalRetrieval(world.old_binding, changed))
    altered_check = _check(world, altered)
    assert not altered_check.passed
    assert all(row.reason == "scope not reproduced"
               for row in altered_check.rows)


def test_formal_p09_isolation_alias_and_near_duplicate(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    touched = _check(world, _plan(
        world, (replace(hold, family="devfam"), excluded)))
    assert not touched.passed and touched.rows[0].reason == "not independent"
    alias = _check(world, _plan(
        world, (replace(hold, aliases=("devfam",)), excluded)))
    assert not alias.passed and alias.rows[0].reason == "not independent"
    shared_family = _check(world, _plan(
        world, (hold, replace(excluded, family="fam-hold"))))
    assert not shared_family.passed
    assert shared_family.rows[1].reason == "not independent"
    shared_alias = _check(world, _plan(
        world, (hold, replace(excluded, aliases=("fam-hold",)))))
    assert not shared_alias.passed
    assert shared_alias.rows[1].reason == "not independent"
    near = "near-duplicate-material"
    touched_near = _check(world, _plan(
        world, (replace(hold, near_duplicates=(near,)), excluded),
        touched_identities=(near,)))
    assert not touched_near.passed
    assert touched_near.rows[0].reason == "not independent"
    shared_material = _check(world, _plan(
        world, (hold, replace(excluded, material_id=hold.material_id))))
    assert not shared_material.passed
    assert shared_material.rows[1].reason == "not independent"
    shared_near = _check(world, _plan(
        world, (replace(hold, near_duplicates=("dup-id",)),
                replace(excluded, near_duplicates=("dup-id",)))))
    assert not shared_near.passed
    assert shared_near.rows[1].reason == "not independent"
    bad_source = SealedSource("seal-bad", "drs", "development", True)
    bad = _check(world, _plan(
        world, (replace(hold, source=bad_source), excluded)))
    assert not bad.passed and bad.rows[0].reason == "not independent"
    development_split = SealedSource(
        "seal-dev", "acceptance", "development", True, reserved=True)
    dev_check = _check(world, _plan(
        world, (replace(hold, source=development_split), excluded)))
    assert not dev_check.passed and dev_check.rows[0].reason == "not independent"
    duplicate_name = _check(world, _plan(world, (hold, replace(excluded, name="hold"))))
    assert not duplicate_name.passed
    assert "duplicate or empty case name" in duplicate_name.rows[1].reason
    missing_family = _check(world, _plan(
        world, (replace(hold, family=""), excluded)))
    assert not missing_family.passed and missing_family.rows[0].reason == "missing family"


def test_formal_p09_observations_registration_evidence_and_publication(
        tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    missing_obs = _case("hold", 7, True, registration=world.reg_digest,
                        observations=())
    check = _check(world, _plan(world, (missing_obs, excluded)))
    assert not check.passed and check.rows[0].reason == "observations incomplete"
    missing_value = _case("hold", None, True, registration=world.reg_digest)
    check = _check(world, _plan(world, (missing_value, excluded)))
    assert not check.passed and check.rows[0].reason == "observations incomplete"
    wrong_reg = _case("hold", 7, True, registration="c" * 64)
    check = _check(world, _plan(world, (wrong_reg, excluded)))
    assert not check.passed and check.rows[0].reason == "case registration mismatch"
    check = _check(world, _plan(world, (hold, excluded)), frozen_digest="b" * 64)
    assert not check.passed
    assert all(row.reason == "registration digest changed" for row in check.rows)
    wrong_evidence = _case("hold", 7, True, registration=world.reg_digest,
                           evidence="f" * 64)
    check = _check(world, _plan(world, (wrong_evidence, excluded)))
    assert not check.passed and check.rows[0].reason == "case evidence mismatch"
    check = _check(world, _plan(world, (hold, excluded), evidence=""))
    assert not check.passed
    assert all(row.reason == "missing frozen evidence digest" for row in check.rows)
    for published in (("evt-1", "evt-1"), ("evt-1", "evt-2")):
        check = _check(world, _plan(world, (hold, excluded)), published=published)
        assert not check.passed
        assert all(row.reason == "duplicate publication" for row in check.rows)
    only_retain = _check(world, _plan(world, (hold,)))
    assert not only_retain.passed


class RecordingScorer:
    def __init__(self, result: object) -> None:
        self.result = result
        self.requests: list[RescoreRequest] = []

    def score(self, request: RescoreRequest) -> RescoreResult:
        self.requests.append(request)
        if isinstance(self.result, BaseException):
            raise self.result
        return cast(RescoreResult, self.result)


def test_formal_p09_rescore_interface_and_failures(tmp_path: Path) -> None:
    world = _p09_world(tmp_path / "world")
    hold = _case("hold", 7, True, registration=world.reg_digest)
    excluded = _case("excluded", 4, False, registration=world.reg_digest)
    scorer = RecordingScorer(RescoreResult("ok", "0.875", "a" * 64))
    check = _check(world, _plan(world, (hold, excluded), rescorer=scorer))
    assert check.passed and check.rescore == "0.875"
    assert check.rescore_audit == "a" * 64
    assert len(scorer.requests) == 1
    request = scorer.requests[0]
    assert len(request.rows) == 2
    assert request.old_commit == world.query.old.commit_id
    assert request.new_commit == world.query.new.commit_id
    assert request.registration_digest == world.reg_digest
    assert request.frozen_digest == world.reg_digest
    assert request.evidence_digest == EVIDENCE
    assert request.cases == (
        ("hold", canonical_digest(("artifact", "hold"))),
        ("excluded", canonical_digest(("artifact", "excluded"))))
    for status in ("failed", "conflict", "missing"):
        scorer_bad = RecordingScorer(
            RescoreResult(status, score="", audit_digest="b" * 64,
                          reason="score unavailable"))
        bad = _check(world, _plan(world, (hold, excluded),
                                  rescorer=scorer_bad))
        assert not bad.passed
        assert bad.rescore.startswith(f"error: rescore {status}:")
        assert bad.rescore_audit == "b" * 64
    error_scorer = RecordingScorer(RuntimeError("score down"))
    failed = _check(world, _plan(world, (hold, excluded),
                                 rescorer=error_scorer))
    assert not failed.passed
    assert "RuntimeError: score down" in failed.rescore
    assert failed.rescore_audit == ""
    invalid = RecordingScorer(object())
    bad = _check(world, _plan(world, (hold, excluded), rescorer=invalid))
    assert not bad.passed and "invalid rescore result" in bad.rescore
    for result in (RescoreResult("ok", "", "a" * 64),
                   RescoreResult("ok", "0.9", "")):
        bad = _check(world, _plan(world, (hold, excluded),
                                  rescorer=RecordingScorer(result)))
        assert not bad.passed and "invalid rescore result" in bad.rescore
    interrupt = RecordingScorer(KeyboardInterrupt("stop"))
    with pytest.raises(KeyboardInterrupt):
        _check(world, _plan(world, (hold, excluded), rescorer=interrupt))
    override = _check(world, _plan(world, (hold, excluded), rescorer=scorer),
                      rescore=lambda rows: f"override:{len(rows)}")
    assert override.passed and override.rescore == "override:2"


def _run_plan(world: _SeededFormal, *, rescorer: Any = None
              ) -> FormalP09Plan:
    query, retrieval = _synthetic_query_bindings(world)
    reg_digest = registration_digest(world.registration)
    cases = (
        _case("hold", 7, True, registration=reg_digest),
        _case("excluded", 4, False, registration=reg_digest),
    )
    return FormalP09Plan(
        scope=formal_scope(world.claim, world.design), query=query,
        retrieval=retrieval, cases=cases, frozen_evidence=EVIDENCE,
        rescorer=rescorer)


def test_formal_p09_run_integration_refuted_supported_and_failures(
        tmp_path: Path) -> None:
    root = tmp_path / "refuted"
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    scorer = RecordingScorer(RescoreResult("ok", "0.9", "c" * 64))
    plan = _run_plan(world, rescorer=scorer)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, FormalLedger(10),
        world.output, freeze=world.freeze, learn=world.learn, p09=plan,
        published=("evt-1",))
    assert result.refuted == 1 and result.published is True
    assert result.receipt is not None and result.pending == ""
    assert result.check is not None and result.check.passed
    assert result.check.rescore == "0.9" and result.check.rescore_audit == "c" * 64
    assert result.hits == ("hold",) and result.excluded == ("excluded",)
    assert result.supported_policy == ""
    row = json.loads(result.index.read_bytes())
    assert row["learn"]["published"] is True
    assert row["learn"]["replay"]["ok"] is True
    assert row["supported_policy"] == ""
    fail_root = tmp_path / "refuted-fail"
    world_fail = _seeded_formal(fail_root, outcomes=("violation", "violation"),
                                g2s=("ADVANCE", "REJECTED"))
    plan_fail = _run_plan(world_fail)
    plan_fail = replace(plan_fail, cases=(
        _case("hold", 7, True,
              registration=registration_digest(world_fail.registration)),))
    failed = run_formal_drs(
        world_fail.prefix, world_fail.registration, world_fail.design,
        world_fail.booking, world_fail.manifest, world_fail.policy,
        world_fail.runtime, FormalLedger(10), world_fail.output,
        freeze=world_fail.freeze, learn=world_fail.learn, p09=plan_fail,
        published=("evt-1",))
    assert failed.refuted == 1 and failed.receipt is None
    assert failed.published is False
    assert failed.pending == "independent validation failed or missing"
    assert not (world_fail.output / "memory").exists()
    support_root = tmp_path / "supported"
    world_sup = _seeded_formal(support_root, outcomes=("violation", "clean"),
                               g2s=("ADVANCE", "ADVANCE"))
    plan_sup = _run_plan(world_sup)
    supported = run_formal_drs(
        world_sup.prefix, world_sup.registration, world_sup.design,
        world_sup.booking, world_sup.manifest, world_sup.policy,
        world_sup.runtime, FormalLedger(10), world_sup.output,
        freeze=world_sup.freeze, learn=world_sup.learn, p09=plan_sup)
    assert supported.supported == 1 and supported.receipt is None
    assert supported.published is False
    assert supported.supported_policy == "no_widen_no_append"
    assert not (world_sup.output / "memory").exists()
    row_sup = json.loads(supported.index.read_bytes())
    assert row_sup["supported_policy"] == "no_widen_no_append"
    assert row_sup["learn"] is None
    append_root = tmp_path / "append"
    world_append = _seeded_formal(append_root,
                                  outcomes=("violation", "clean"),
                                  g2s=("ADVANCE", "ADVANCE"))
    with pytest.raises(ValueError, match="SUPPORTED evidence append"):
        run_formal_drs(
            world_append.prefix, world_append.registration, world_append.design,
            world_append.booking, world_append.manifest, world_append.policy,
            world_append.runtime, FormalLedger(10), world_append.output,
            freeze=world_append.freeze, learn=world_append.learn,
            append_supported=True)
    assert world_append.runtime.calls == []
    assert not world_append.output.exists()
    conflict_root = tmp_path / "conflict"
    world_conflict = _seeded_formal(conflict_root,
                                    outcomes=("violation", "violation"),
                                    g2s=("ADVANCE", "REJECTED"))
    with pytest.raises(ValueError, match="choose either formal P09"):
        run_formal_drs(
            world_conflict.prefix, world_conflict.registration,
            world_conflict.design, world_conflict.booking,
            world_conflict.manifest, world_conflict.policy,
            world_conflict.runtime, FormalLedger(10), world_conflict.output,
            freeze=world_conflict.freeze,
            validation=_validation(registration_digest(
                world_conflict.registration)),
            p09=_run_plan(world_conflict))
    assert world_conflict.runtime.calls == []


def _stages() -> tuple[tuple[FormalStageResult, FormalStageResult],
                       tuple[FormalStageResult, FormalStageResult]]:
    return (
        (FormalStageResult("C", "initial", "ADMITTED", "r", "g"),
         FormalStageResult("C", "final", "REPORTED", "r2", "g2",
                           hard_status="PASSED")),
        (FormalStageResult("T", "initial", "ADMITTED", "r3", "g3"),
         FormalStageResult("T", "final", "REPORTED", "r4", "g4",
                           hard_status="PASSED")),
    )


def test_formal_settlement_audit_protocol_and_policy_edges(
        tmp_path: Path) -> None:
    world_root = tmp_path / "world"
    p09 = _p09_world(world_root)
    assert p09.result.published and p09.result.receipt is not None
    row = json.loads(p09.result.index.read_bytes())
    audit_relative = row["learn"]["audit"]
    assert isinstance(audit_relative, str) and audit_relative.startswith(
        "audit/formal-drs/")
    audit_path = p09.private_memory / audit_relative
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_bytes())
    assert isinstance(audit, list) and len(audit) == 8
    protocol = audit[3]
    assert isinstance(protocol, dict) and len(protocol["arms"]) == 2
    assert {arm["arm"] for arm in protocol["arms"]} == {
        "control", "experimental"}
    assert audit[4]["status"] == "REFUTED"
    settlement_record = (
        p09.private_memory / "audit" / "settlements"
        / f"{p09.result.receipt.event_id}.json")
    assert settlement_record.is_file()
    record = json.loads(settlement_record.read_bytes())
    assert record["format_version"] == 1
    assert record["sealed_task"]["origin"] == "drs"
    assert record["sealed_task"]["split"] == "development"
    assert record["proposal"]["operation"] == "refine"
    assert record["proposal"]["claims"][0]["kind"] == "counterexample"
    assert record["g3"]["outcome"] == "publish"
    assert record["g3"]["publishable"] is True
    assert record["g3"]["verdicts"][0]["status"] == "verified_counterexample"
    assert isinstance(record["protocol_digest"], str)
    assert record["revision"]["revision"] == 2
    world = _seeded_formal(tmp_path / "edges",
                           outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    source_denied = replace(world.claim, origin="acceptance")
    denied = settle_formal(
        world.prefix, source_denied, world.design, world.booking, "plan",
        FormalVerdict("REFUTED"), _stages(), world.learn,
        tmp_path / "out-denied", world.freeze, world.manifest)
    assert denied.receipt is None and not denied.published
    assert "learn source not permitted" in denied.pending
    add_claim = replace(world.claim, opening_revision=None, experience_id=None)
    add = settle_formal(
        world.prefix, add_claim, world.design, world.booking, "plan",
        FormalVerdict("REFUTED"), _stages(), world.learn,
        tmp_path / "out-add", world.freeze, world.manifest)
    assert add.receipt is None and "add path" in add.pending
    with pytest.raises(ValueError, match="formal learn archive differs"):
        settle_formal(
            world.prefix, world.claim, world.design, world.booking, "plan",
            FormalVerdict("REFUTED"), _stages(),
            FormalLearn(EvidenceArchive(tmp_path / "other-archive"),
                        world.learn.policy, world.learn.refs,
                        world.learn.revision),
            tmp_path / "out-archive", world.freeze, world.manifest)
    bad_design = replace(world.design, scope=replace(
        world.design.scope, hi=9))
    with pytest.raises(ValueError, match="claim and design are not aligned"):
        settle_formal(
            world.prefix, world.claim, bad_design, world.booking, "plan",
            FormalVerdict("REFUTED"), _stages(), world.learn,
            tmp_path / "out-align", world.freeze, world.manifest)
    no_scope = replace(world.claim, opening_revision=None, experience_id=None)
    with pytest.raises(ValueError, match="opening"):
        formal_scope(no_scope, world.design)
