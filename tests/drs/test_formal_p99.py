"""Formal P99 offline tests: parallel formal path with fake runtimes only."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.formal_booking import FormalLedger, book_pair
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    ClaimSource,
    FormalClaim,
    FormalDesign,
    FormalEvidence,
    FormalManifest,
    FormalPolicy,
    PairBooking,
    freeze_manifest,
)
from rsi_eda.drs.formal_run import (
    close_formal,
    replay_formal,
    restore_formal,
    run_formal_drs,
)
from rsi_eda.drs.formal_runtime import (
    AuthorizedRuntime,
    FormalSideSpec,
    FormalStageResult,
    derive_formal_sides,
    require_manifest,
)
from rsi_eda.drs.formal_settlement import FormalLearn
from rsi_eda.drs.formal_source import (
    FormalPrefix,
    load_claim_registration,
    load_formal_prefix,
    prefix_claim_facts,
    select_formal_claim,
)
from rsi_eda.drs.formal_validation import IndependentCase, check_independent
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import ArtifactRef, EvidenceRecord
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.wide.prefix import Prefix
from .test_settlement import REFS, TEXT, seeded

TOOLS = ("install_before", "install_after", "route", "normalize", "sanity",
         "initial_drc", "final_drc", "g2")
_FIXED = ("gap", "roles", "connections", "permissions", "neighborhood", "interval")
_ARTIFACTS = {
    "C": (b"formal-initial-C", b"formal-final-C", b"formal-report-C"),
    "T": (b"formal-initial-T", b"formal-final-T", b"formal-report-T"),
}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _manifest() -> FormalManifest:
    return freeze_manifest("user-and-s0-offline-test", TOOLS)


def _design(*, expected: tuple[str, str] = ("violation", "clean")) -> FormalDesign:
    return FormalDesign(
        pair_id="p1", metric="margin", metrics=("margin", "hard"), variable="margin",
        fixed=_FIXED, actions=("translate_x",), scope=Interval(6, 8), unit="dbu",
        tolerance=0, expected=expected)


def _synthetic_prefix(root: Path, *, claims: int = 0, disputes: int = 0,
                      proposals: dict[str, object] | None = None) -> FormalPrefix:
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "formal-prefix"
    folder.mkdir()
    memory = root / "memory"
    memory.mkdir()
    state = {
        "version": 1,
        "batches": [{"queues": {"claims": [{"claim": i} for i in range(claims)],
                                 "disputes": [{"dispute": i} for i in range(disputes)],
                                 "interactions": []},
                      "decisions": []}],
        "commit": "c" * 64,
        "snapshot": {"snapshot_id": "s" * 64, "sha256": "d" * 64},
        "memory": str(memory),
        "evidence": {},
    }
    raw = json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    ref = folder / "prefix.json"
    ref.write_bytes(raw)
    digest = _sha(raw)
    index: dict[str, object] = {"version": 1, "digest": digest, "prefix": str(ref)}
    if proposals is not None:
        index["proposals"] = proposals
    index_path = folder / "index.json"
    index_path.write_bytes(json.dumps(index, sort_keys=True).encode())
    index_sha = _sha(index_path.read_bytes())
    return FormalPrefix(ref, index_path, index_sha, Prefix(ref, digest, raw))


def _evidence(root: Path, data: bytes = b"frozen formal evidence") -> tuple[FormalEvidence, ...]:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "frozen-evidence.txt"
    path.write_bytes(data)
    return (FormalEvidence(str(path), _sha(data)),)


def _claim(prefix: FormalPrefix, evidence: tuple[FormalEvidence, ...], *,
           claim_id: str = "claim-1", origin: str = "drs",
           proposition: str = "translate_x clears spacing without new via",
           expected: tuple[str, str] = ("violation", "clean"),
           opening_revision: int | None = 1,
           experience_id: str | None = "exp-000001",
           authorization: str = "dev-approval",
           scope: Interval = Interval(2, 8),
           source_seal: str = "dev") -> FormalClaim:
    return FormalClaim(
        claim_id=claim_id, origin=origin, prefix=prefix.binding(),
        source=ClaimSource(source_seal, "p1", "e" * 64, "development"),
        proposition=proposition, metric="margin", rule_bundle="controlled",
        layer=1, roles=("left", "right"), scope=scope, action="translate_x",
        expected=expected, opening_revision=opening_revision, evidence=evidence,
        permits=(LearningPermit(source_seal, ("selection", "learn"), True),),
        authorization=authorization, experience_id=experience_id)


def _write_registration(path: Path, claims: tuple[FormalClaim, ...]) -> Path:
    body = {"version": 1, "claims": [asdict(claim) for claim in claims]}
    path.write_bytes(json.dumps(body, sort_keys=True).encode())
    return path


def _booking(prefix: FormalPrefix, output: Path, manifest: FormalManifest, *,
             pair_id: str = "p1", claim_id: str = "claim-1", repeat: int = 1,
             required_drc: int = 4, base_commit: str | None = None,
             base_snapshot: str | None = None) -> PairBooking:
    state = prefix.state()
    return PairBooking(
        pair_id=pair_id, claim_id=claim_id,
        base_commit=str(state["commit"]) if base_commit is None else base_commit,
        base_snapshot=str(state["snapshot"]["sha256"]) if base_snapshot is None
        else base_snapshot,
        block="block-1", inputs=("input-1",), required_drc=required_drc,
        repeat=repeat, seed=7, manifest=manifest.digest, output=str(output))


def _world(root: Path, *, policy: FormalPolicy | None = None
           ) -> tuple[FormalPrefix, ClaimRegistration, FormalDesign, FormalManifest, FormalClaim]:
    policy = policy or FormalPolicy()
    prefix = _synthetic_prefix(root)
    evidence = _evidence(root)
    claim = _claim(prefix, evidence)
    path = _write_registration(root / "claims.json", (claim,))
    registration = load_claim_registration(path, prefix, policy)
    return prefix, registration, _design(), _manifest(), claim


class FakeRuntime:
    """Recorded offline formal runtime; never touches a real tool."""

    def __init__(self, *, outcomes: tuple[str, str] = ("violation", "clean"),
                 g2: tuple[str, str] = ("ADVANCE", "ADVANCE"),
                 final_fail: str = "", initial_fail: str = "",
                 confound: bool = False, bad_action: bool = False,
                 interrupt: str = "") -> None:
        self.calls: list[tuple[str, str]] = []
        self.outcomes = outcomes
        self.g2s = g2
        self.final_fail = final_fail
        self.initial_fail = initial_fail
        self.confound = confound
        self.bad_action = bad_action
        self.interrupt = interrupt

    def install_before(self, request: FormalSideSpec) -> str:
        self.calls.append(("install_before", request.side))
        return "identity"

    def install_after(self, request: FormalSideSpec) -> str:
        self.calls.append(("install_after", request.side))
        return "identity"

    def route(self, request: FormalSideSpec) -> str:
        self.calls.append(("route", request.side))
        return "routed"

    def normalize(self, request: FormalSideSpec) -> str:
        self.calls.append(("normalize", request.side))
        return "normalized"

    def sanity(self, request: FormalSideSpec) -> str:
        self.calls.append(("sanity", request.side))
        return "clean"

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        self.calls.append(("initial_drc", request.side))
        if self.initial_fail == request.side:
            return FormalStageResult(request.side, "initial", "REJECTED",
                                     _sha(b"start-rejected"), _sha(b"start-rejected"),
                                     reason="markers_unexpected")
        return FormalStageResult(request.side, "initial", "ADMITTED",
                                 _sha(b"start-report-" + request.side.encode()),
                                 _sha(_ARTIFACTS[request.side][0]))

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        self.calls.append(("final_drc", request.side))
        if self.interrupt == request.side:
            raise KeyboardInterrupt("offline interrupt")
        if self.final_fail == request.side:
            raise TimeoutError("offline timeout")
        index = 0 if request.side == "C" else 1
        action_digest = _sha(b"wrong-action") if self.bad_action else _sha(action.encode())
        return FormalStageResult(
            request.side, "final", "REPORTED",
            _sha(_ARTIFACTS[request.side][2]), _sha(_ARTIFACTS[request.side][1]),
            action_digest=action_digest, hard_status="PASSED",
            outcome=self.outcomes[index],
            new_via=bool(index == 1 and self.outcomes[1] == "violation"),
            confounded=self.confound)

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        self.calls.append(("g2", request.side))
        return self.g2s[0 if request.side == "C" else 1]


def test_formal_prefix_requires_accepted_p(tmp_path: Path) -> None:
    p, _, _, _ = seeded(tmp_path)
    folder = tmp_path / "formal-p"
    folder.mkdir()
    ref = folder / "prefix.json"
    ref.write_bytes(p.ref.read_bytes())
    index = folder / "index.json"
    index.write_text(json.dumps({"version": 1, "digest": p.digest, "prefix": str(ref)}))
    index_sha = _sha(index.read_bytes())
    loaded = load_formal_prefix(ref, p.digest, index_sha)
    assert loaded.prefix.digest == p.digest
    assert loaded.binding().digest == p.digest
    assert loaded.binding().index_sha == index_sha
    with pytest.raises(ValueError):
        load_formal_prefix(ref, p.digest, "0" * 64)
    with pytest.raises(ValueError):
        load_formal_prefix(ref, "0" * 64, index_sha)
    with pytest.raises(ValueError):
        load_formal_prefix(p.ref, p.digest, index_sha)
    bad = tmp_path / "bad"
    bad.mkdir()
    bad_ref = bad / "prefix.json"
    bad_ref.write_bytes(p.ref.read_bytes() + b" ")
    bad_index = bad / "index.json"
    bad_index.write_text(json.dumps({"version": 1, "digest": p.digest,
                                     "prefix": str(bad_ref)}))
    with pytest.raises(ValueError):
        load_formal_prefix(bad_ref, p.digest, _sha(bad_index.read_bytes()))
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    (tampered / "prefix.json").write_bytes(p.ref.read_bytes())
    ti = tampered / "index.json"
    ti.write_text(json.dumps({"version": 1, "digest": p.digest,
                              "prefix": str(tampered / "prefix.json")}))
    good_sha = _sha(ti.read_bytes())
    ti.write_bytes(ti.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load_formal_prefix(tampered / "prefix.json", p.digest, good_sha)


def test_formal_v8_shape_prefix_stalls_before_runtime(tmp_path: Path) -> None:
    p, _, _, _ = seeded(tmp_path)
    folder = tmp_path / "formal-p"
    folder.mkdir()
    ref = folder / "prefix.json"
    ref.write_bytes(p.ref.read_bytes())
    index = folder / "index.json"
    index.write_text(json.dumps({
        "version": 1, "digest": p.digest, "prefix": str(ref),
        "proposals": {
            "w-000001": {"operation": "no_update", "claims": []},
            "w-000002": {"operation": "dispute", "claims": []},
        }}))
    prefix = load_formal_prefix(ref, p.digest, _sha(index.read_bytes()))
    facts = prefix_claim_facts(prefix)
    assert facts["queues_claims"] == 0
    assert facts["queues_disputes"] == 0
    assert facts["proposal_claims"] == 0
    runtime = FakeRuntime()
    ledger = FormalLedger(10)
    manifest = _manifest()
    design = _design()
    output = tmp_path / "stalled"
    booking = _booking(prefix, output, manifest)
    result = run_formal_drs(prefix, None, design, booking, manifest, FormalPolicy(),
                            runtime, ledger, output)
    assert result.planned == 0 and result.stalled == 1 and result.valid == 0
    assert result.spent == 0 and result.remaining == 10
    assert ledger.remaining == 10 and ledger.held == 0 and ledger.spent == 0
    assert runtime.calls == []
    assert result.formal is True and result.controlled is False
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["counts"]["stalled"] == 1
    assert row["verdict"]["status"] == "STALLED"
    assert any("eligible claim" in item for item in result.reasons)


def test_formal_claim_registration_schema_and_freeze(tmp_path: Path) -> None:
    prefix = _synthetic_prefix(tmp_path)
    evidence = _evidence(tmp_path)
    claim = _claim(prefix, evidence)
    path = _write_registration(tmp_path / "claims.json", (claim,))
    registration = load_claim_registration(path, prefix, FormalPolicy())
    assert registration.version == 1
    assert registration.claims == (claim,)
    base = json.loads(path.read_bytes())

    def write(node: dict[str, object]) -> Path:
        out = tmp_path / "bad-claims.json"
        out.write_bytes(json.dumps(node, sort_keys=True).encode())
        return out

    duplicate = dict(base)
    duplicate["claims"] = [base["claims"][0], base["claims"][0]]
    with pytest.raises(ValueError):
        load_claim_registration(write(duplicate), prefix, FormalPolicy())

    def changed(mutate: Callable[[dict[str, Any]], None]) -> Path:
        node = json.loads(json.dumps(base))
        mutate(node["claims"][0])
        return write(node)

    def _set(key: str, value: object) -> Callable[[dict[str, Any]], None]:
        def apply(item: dict[str, Any]) -> None:
            item[key] = value
        return apply

    for mutation in (
        _set("prefix", {**base["claims"][0]["prefix"], "commit": "f" * 64}),
        _set("origin", "acceptance"),
        _set("source", {**base["claims"][0]["source"], "split": "evaluation"}),
        _set("permits", []),
        _set("proposition", ""),
        _set("proposition", "does this clear spacing?"),
        _set("opening_revision", None),
        _set("evidence", [{"path": base["claims"][0]["evidence"][0]["path"],
                           "sha256": "0" * 64}]),
        _set("evidence", [{"path": str(tmp_path / "missing.json"),
                           "sha256": "0" * 64}]),
    ):
        with pytest.raises(ValueError):
            load_claim_registration(changed(mutation), prefix, FormalPolicy())
    missing_key = json.loads(json.dumps(base))
    del missing_key["claims"][0]["metric"]
    with pytest.raises(ValueError):
        load_claim_registration(write(missing_key), prefix, FormalPolicy())
    extra_key = json.loads(json.dumps(base))
    extra_key["claims"][0]["extra"] = 1
    with pytest.raises(ValueError):
        load_claim_registration(write(extra_key), prefix, FormalPolicy())
    add_claim = _claim(prefix, evidence, opening_revision=None, experience_id=None,
                       authorization="add-authorized")
    add_path = _write_registration(tmp_path / "add-claims.json", (add_claim,))
    with pytest.raises(ValueError):
        load_claim_registration(add_path, prefix, FormalPolicy())
    loaded = load_claim_registration(add_path, prefix, FormalPolicy(allow_add=True))
    assert loaded.claims[0].opening_revision is None
    selection = select_formal_claim(prefix, ClaimRegistration(1, ()), FormalPolicy())
    assert selection.status == "STALLED" and "eligible claim" in selection.missing


def test_formal_booking_requires_four_drc_and_exclusive_output(tmp_path: Path) -> None:
    prefix, registration, design, manifest, _ = _world(tmp_path)
    policy = FormalPolicy()
    low = FormalLedger(3)
    short = book_pair(registration, _booking(prefix, tmp_path / "out-short", manifest),
                      manifest, policy, low, prefix=prefix)
    assert short.status == "STALLED" and short.reason == "drc:1" and short.reserved == 0
    assert low.remaining == 3 and low.held == 0 and low.spent == 0
    ledger = FormalLedger(5)
    first = book_pair(registration, _booking(prefix, tmp_path / "out-1", manifest),
                      manifest, policy, ledger, prefix=prefix)
    assert first.status == "RESERVED" and first.reserved == 4
    assert ledger.held == 4 and ledger.remaining == 1
    duplicate_pair = book_pair(
        registration, _booking(prefix, tmp_path / "out-2", manifest),
        manifest, policy, ledger, prefix=prefix)
    assert duplicate_pair.reason == "duplicate pair"
    duplicate_repeat = book_pair(
        registration, _booking(prefix, tmp_path / "out-3", manifest, pair_id="p2"),
        manifest, policy, ledger, prefix=prefix)
    assert duplicate_repeat.reason == "duplicate repeat"
    repeat_limit = book_pair(
        registration, _booking(prefix, tmp_path / "out-4", manifest, pair_id="p3",
                               repeat=2),
        manifest, policy, ledger, prefix=prefix)
    assert repeat_limit.reason == "repeat exceeds policy"
    assert ledger.held == 4 and ledger.spent == 0
    taken = tmp_path / "out-taken"
    taken.mkdir()
    exclusive = book_pair(registration, _booking(prefix, taken, manifest),
                          manifest, policy, FormalLedger(8), prefix=prefix)
    assert exclusive.reason == "output not exclusive"
    other = freeze_manifest("another-authorization", TOOLS)
    mismatch = book_pair(registration, _booking(prefix, tmp_path / "out-5", manifest),
                         other, policy, FormalLedger(8), prefix=prefix)
    assert mismatch.reason == "manifest mismatch"
    no_manifest = book_pair(registration, _booking(prefix, tmp_path / "out-6", manifest),
                            None, policy, FormalLedger(8), prefix=prefix)
    assert no_manifest.reason == "missing formal manifest"
    rule = book_pair(registration,
                     _booking(prefix, tmp_path / "out-7", manifest, required_drc=4),
                     manifest, FormalPolicy(required_drc=5), FormalLedger(8), prefix=prefix)
    assert rule.reason == "budget rule mismatch"
    base = book_pair(registration,
                     _booking(prefix, tmp_path / "out-8", manifest, base_commit="f" * 64),
                     manifest, policy, FormalLedger(8), prefix=prefix)
    assert base.reason == "base version mismatch"


def test_formal_flow_supported_two_g1_four_reports(tmp_path: Path) -> None:
    prefix, registration, design, manifest, _ = _world(tmp_path)
    runtime = FakeRuntime(outcomes=("violation", "clean"))
    ledger = FormalLedger(6)
    output = tmp_path / "run"
    booking = _booking(prefix, output, manifest)
    cases = (
        IndependentCase("hit", True, True, True, False, True, True, family="f1"),
        IndependentCase("excluded", False, True, False, True, True, True, family="f2"),
    )
    result = run_formal_drs(
        prefix, registration, design, booking, manifest, FormalPolicy(), runtime,
        ledger, output, validation=cases, published=("evt-1",),
        touched=("devfam",), rescore=lambda rows: f"re-scored:{len(rows)}")
    assert result.formal is True and result.controlled is False
    assert result.planned == result.valid == result.supported == 1
    assert result.refuted == result.inconclusive == result.invalid == result.stalled == 0
    assert result.confounded == 0 and result.spent == 4 and result.remaining == 2
    assert ledger.spent == 4 and ledger.held == 0
    assert result.receipt is None and result.pending == ""
    assert result.check is not None and result.check.passed
    assert result.check.rescore == "re-scored:2"
    assert result.hits == ("hit",) and result.excluded == ("excluded",)
    drc = [call for call in runtime.calls if call[0] in ("initial_drc", "final_drc")]
    assert drc == [("initial_drc", "C"), ("initial_drc", "T"),
                   ("final_drc", "C"), ("final_drc", "T")]
    assert [call for call in runtime.calls if call[0] == "install_before"] == [
        ("install_before", "C"), ("install_before", "T")]
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert set(row["stages"]) == {"C", "T"}
    assert row["ledger"]["spent"] == 4 and row["ledger"]["held"] == 0
    assert row["verdict"]["status"] == "SUPPORTED"


def test_formal_flow_refuted_without_learn(tmp_path: Path) -> None:
    prefix, registration, design, manifest, _ = _world(tmp_path)
    runtime = FakeRuntime(outcomes=("violation", "violation"),
                          g2=("ADVANCE", "REJECTED"))
    ledger = FormalLedger(5)
    output = tmp_path / "refuted"
    booking = _booking(prefix, output, manifest)
    result = run_formal_drs(prefix, registration, design, booking, manifest,
                            FormalPolicy(), runtime, ledger, output)
    assert result.refuted == result.valid == 1 and result.supported == 0
    assert result.pending == "no approved Learn input" and result.receipt is None
    assert result.spent == 4 and result.remaining == 1
    assert any("refuted" in reason for reason in result.reasons)


def test_formal_missing_side_report_and_no_rerun(tmp_path: Path) -> None:
    case = tmp_path / "final"
    prefix, registration, design, manifest, _ = _world(case)
    runtime = FakeRuntime(final_fail="T")
    ledger = FormalLedger(7)
    output = case / "run"
    booking = _booking(prefix, output, manifest)
    result = run_formal_drs(prefix, registration, design, booking, manifest,
                            FormalPolicy(), runtime, ledger, output)
    assert result.planned == result.invalid == 1 and result.valid == 0
    assert result.spent == 4 and result.remaining == 3
    assert any("T:final_report" in reason for reason in result.reasons)
    assert [call[0] for call in runtime.calls].count("final_drc") == 2
    assert [call[0] for call in runtime.calls].count("initial_drc") == 2
    case2 = tmp_path / "initial"
    prefix2, registration2, design2, manifest2, _ = _world(case2)
    runtime2 = FakeRuntime(initial_fail="T")
    ledger2 = FormalLedger(7)
    output2 = case2 / "run"
    booking2 = _booking(prefix2, output2, manifest2)
    result2 = run_formal_drs(prefix2, registration2, design2, booking2, manifest2,
                             FormalPolicy(), runtime2, ledger2, output2)
    assert result2.planned == result2.invalid == 1 and result2.valid == 0
    assert result2.spent == 2 and result2.remaining == 5
    assert ledger2.held == 2
    assert "T:g1:REJECTED:markers_unexpected" in result2.reasons
    assert [call[0] for call in runtime2.calls].count("final_drc") == 0
    row = json.loads(result2.index.read_bytes())
    assert row["stages"]["T"]["final"]["reason"] == "not_run"


def test_formal_confounded_and_g2_are_inconclusive_and_binding_invalid(tmp_path: Path) -> None:
    case = tmp_path / "confounded"
    prefix, registration, design, manifest, _ = _world(case)
    runtime = FakeRuntime(confound=True)
    ledger = FormalLedger(6)
    output = case / "run"
    result = run_formal_drs(prefix, registration, design,
                            _booking(prefix, output, manifest), manifest,
                            FormalPolicy(), runtime, ledger, output)
    assert result.inconclusive == 1 and result.confounded == 1 and result.valid == 0
    assert any("C:confounded" in reason for reason in result.reasons)
    case2 = tmp_path / "g2"
    prefix2, registration2, design2, manifest2, _ = _world(case2)
    runtime2 = FakeRuntime(g2=("ADVANCE", "UNVERIFIED"))
    ledger2 = FormalLedger(6)
    output2 = case2 / "run"
    result2 = run_formal_drs(prefix2, registration2, design2,
                             _booking(prefix2, output2, manifest2), manifest2,
                             FormalPolicy(), runtime2, ledger2, output2)
    assert result2.inconclusive == 1 and result2.confounded == 0 and result2.valid == 0
    assert any("T:g2:UNVERIFIED" in reason for reason in result2.reasons)
    case3 = tmp_path / "action"
    prefix3, registration3, design3, manifest3, _ = _world(case3)
    runtime3 = FakeRuntime(bad_action=True)
    ledger3 = FormalLedger(6)
    output3 = case3 / "run"
    result3 = run_formal_drs(prefix3, registration3, design3,
                             _booking(prefix3, output3, manifest3), manifest3,
                             FormalPolicy(), runtime3, ledger3, output3)
    assert result3.invalid == 1 and result3.valid == 0
    assert any("action_binding" in reason for reason in result3.reasons)


def test_formal_independent_validation_hits_excludes_and_isolation() -> None:
    digest = "a" * 64
    cases = (
        IndependentCase("hit", True, True, True, False, True, True, family="f1"),
        IndependentCase("excluded", False, True, False, True, True, True, family="f2"),
    )
    good = check_independent(cases, registration_digest=digest, frozen_digest=digest,
                             published=("evt-1",), touched_families=("devfam",))
    assert good.passed and good.rescore == "not_applicable"
    assert [row.reason for row in good.rows] == ["", ""]
    assert good.published_count == 1
    scored = check_independent(cases, registration_digest=digest, frozen_digest=digest,
                               published=("evt-1",),
                               rescore=lambda rows: f"scored:{len(rows)}")
    assert scored.rescore == "scored:2"
    changed = check_independent(cases, registration_digest=digest,
                                frozen_digest="b" * 64, published=("evt-1",))
    assert not changed.passed
    assert all("registration digest changed" in row.reason for row in changed.rows)
    duplicate = check_independent(cases, registration_digest=digest,
                                  frozen_digest=digest, published=("evt-1", "evt-1"))
    assert not duplicate.passed
    assert all("duplicate publication" in row.reason for row in duplicate.rows)
    unobserved = check_independent(
        (IndependentCase("hit", True, True, True, False, False, True),
         cases[1]), registration_digest=digest, frozen_digest=digest,
        published=("evt-1",))
    assert not unobserved.passed
    assert "observations incomplete" in unobserved.rows[0].reason
    foreign = check_independent(
        (IndependentCase("hit", True, True, True, False, True, True, family="devfam"),
         cases[1]), registration_digest=digest, frozen_digest=digest,
        published=("evt-1",), touched_families=("devfam",))
    assert not foreign.passed and foreign.rows[0].reason == "not independent"
    wrong_retain = check_independent(
        (IndependentCase("hit", True, True, True, True, True, True),
         cases[1]), registration_digest=digest, frozen_digest=digest,
        published=("evt-1",))
    assert not wrong_retain.passed
    assert wrong_retain.rows[0].reason == "scope not reproduced"
    wrong_exclude = check_independent(
        (cases[0], IndependentCase("excluded", False, True, True, False, True, True)),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not wrong_exclude.passed
    assert wrong_exclude.rows[1].reason == "scope not reproduced"
    duplicated_name = check_independent(
        (cases[0], IndependentCase("hit", False, True, False, True, True, True)),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not duplicated_name.passed
    assert "duplicate or empty case name" in duplicated_name.rows[1].reason
    only_retain = check_independent(
        (cases[0],), registration_digest=digest, frozen_digest=digest,
        published=("evt-1",))
    assert not only_retain.passed


@dataclass
class _SeededFormal:
    prefix: FormalPrefix
    registration: ClaimRegistration
    design: FormalDesign
    manifest: FormalManifest
    booking: PairBooking
    runtime: FakeRuntime
    learn: FormalLearn
    output: Path
    policy: FormalPolicy
    registration_path: Path


def _seeded_formal(root: Path, *, outcomes: tuple[str, str],
                   g2s: tuple[str, str]) -> _SeededFormal:
    root.mkdir(parents=True, exist_ok=True)
    p, _, spolicy, revision = seeded(root)
    folder = root / "formal-p"
    folder.mkdir()
    ref = folder / "prefix.json"
    ref.write_bytes(p.ref.read_bytes())
    index = folder / "index.json"
    index.write_text(json.dumps({"version": 1, "digest": p.digest, "prefix": str(ref)}))
    prefix = load_formal_prefix(ref, p.digest, _sha(index.read_bytes()))
    manifest = _manifest()
    design = _design()
    policy = FormalPolicy()
    claim = _claim(prefix, _evidence(root), proposition=TEXT, scope=Interval(2, 8))
    reg_path = _write_registration(root / "claims.json", (claim,))
    registration = load_claim_registration(reg_path, prefix, policy)
    output = root / "run"
    booking = _booking(prefix, output, manifest)
    probe = FormalLedger(10)
    reserved = book_pair(registration, booking, manifest, policy, probe, prefix=prefix)
    assert reserved.status == "RESERVED"
    for i, evidence_id in enumerate(REFS):
        side = "C" if i == 0 else "T"
        start, final, report = _ARTIFACTS[side]
        outcome = "succeeded" if g2s[i] == "ADVANCE" else "failed"
        record = EvidenceRecord(
            evidence_id=evidence_id, run_id=reserved.identity, task_id="p1",
            revision=0, attempt_id=0, origin="drs", split="development",
            formal=True, sealed=True,
            input=ArtifactRef("input", _sha(start)),
            candidate=ArtifactRef("candidate", _sha(final)),
            report=ArtifactRef("report", _sha(report)),
            rule_bundle="controlled", action="translate_x", interval=(6, 8),
            unit="dbu", hard_status="PASSED", outcome=outcome)
        spolicy.archive.seal(record, {"input": start, "candidate": final,
                                      "report": report})
    learn = FormalLearn(spolicy.archive, spolicy, REFS, revision)
    runtime = FakeRuntime(outcomes=outcomes, g2=g2s)
    return _SeededFormal(prefix, registration, design, manifest, booking, runtime,
                         learn, output, policy, reg_path)


def test_formal_settlement_refuted_publishes(tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    ledger = FormalLedger(10)
    source = ObjectStore(Path(str(world.prefix.state()["memory"])))
    before = read_pointer(source)
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            world.booking, world.manifest, world.policy, world.runtime,
                            ledger, world.output, learn=world.learn)
    assert result.refuted == result.valid == 1 and result.receipt is not None
    assert result.receipt.status == "PUBLISHED" and result.pending == ""
    assert result.spent == 4 and result.remaining == 6
    private = ObjectStore(world.output / "memory")
    assert read_pointer(private).commit_id == result.receipt.commit_id
    assert read_pointer(source) == before
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["verdict"]["status"] == "REFUTED"
    assert row["receipt"]["status"] == "PUBLISHED"


def test_formal_supported_does_not_publish_or_widen_scope(tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path, outcomes=("violation", "clean"),
                           g2s=("ADVANCE", "ADVANCE"))
    ledger = FormalLedger(10)
    source = ObjectStore(Path(str(world.prefix.state()["memory"])))
    before = read_pointer(source)
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            world.booking, world.manifest, world.policy, world.runtime,
                            ledger, world.output, learn=world.learn)
    assert result.supported == result.valid == 1 and result.receipt is None
    assert result.pending == "" and result.spent == 4 and result.remaining == 6
    assert not (world.output / "memory").exists()
    assert read_pointer(source) == before


def test_formal_crash_interrupt_preserves_ledger_and_no_rerun(tmp_path: Path) -> None:
    root = tmp_path / "case"
    prefix, registration, design, manifest, _ = _world(root)
    runtime = FakeRuntime(interrupt="T")
    ledger = FormalLedger(7)
    output = root / "run"
    booking = _booking(prefix, output, manifest)
    with pytest.raises(KeyboardInterrupt):
        run_formal_drs(prefix, registration, design, booking, manifest,
                       FormalPolicy(), runtime, ledger, output)
    row = json.loads((output / "index.json").read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["verdict"]["status"] == "INVALID"
    assert row["counts"]["invalid"] == 1
    assert row["ledger"]["spent"] == 4 and row["ledger"]["held"] == 0
    assert ledger.spent == 4 and ledger.remaining == 3
    calls = len(runtime.calls)
    anchor = close_formal(output, prefix)
    restored = restore_formal(output / "anchor.json", prefix)
    assert restored.status == "INVALID"
    assert restored.spent == 4 and restored.remaining == 3
    assert restored.formal is True and restored.controlled is False
    assert anchor.index_sha == restored.index_sha
    replay = replay_formal(output / "anchor.json", prefix)
    assert replay.ok is True and len(runtime.calls) == calls
    with pytest.raises(ValueError, match="no rerun"):
        run_formal_drs(prefix, registration, design, booking, manifest,
                       FormalPolicy(), runtime, ledger, output)
    second = root / "second"
    booking2 = _booking(prefix, second, manifest)
    stalled = run_formal_drs(prefix, registration, design, booking2, manifest,
                             FormalPolicy(), runtime, ledger, second)
    assert stalled.stalled == 1 and stalled.planned == 1
    assert stalled.spent == 4 and stalled.remaining == 3
    assert any("duplicate pair" in reason for reason in stalled.reasons)
    assert len(runtime.calls) == calls


def test_formal_manifest_gate_fail_closed_and_authorized_runtime(tmp_path: Path) -> None:
    root = tmp_path / "case"
    prefix, registration, design, manifest, claim = _world(root)
    runtime = FakeRuntime()
    ledger = FormalLedger(6)
    output = root / "no-manifest"
    result = run_formal_drs(prefix, registration, design,
                            _booking(prefix, output, manifest), None,
                            FormalPolicy(), runtime, ledger, output)
    assert result.stalled == 1 and result.planned == 1 and result.spent == 0
    assert result.remaining == 6 and runtime.calls == [] and ledger.held == 0
    tampered = FormalManifest(manifest.authorization, manifest.tools, "0" * 64)
    output2 = root / "tampered"
    result2 = run_formal_drs(prefix, registration, design,
                             _booking(prefix, output2, manifest), tampered,
                             FormalPolicy(), runtime, ledger, output2)
    assert result2.stalled == 1 and runtime.calls == [] and result2.spent == 0
    inner = FakeRuntime()
    spec_c, spec_t = derive_formal_sides(claim, design, _booking(
        prefix, root / "sides", manifest))
    assert spec_c.base_digest == spec_t.base_digest
    assert spec_c.side == "C" and spec_t.side == "T"
    gate = AuthorizedRuntime(None, inner)
    with pytest.raises(PermissionError):
        gate.install_before(spec_c)
    assert inner.calls == []
    partial = freeze_manifest("partial", ("install_before",))
    gate2 = AuthorizedRuntime(partial, inner)
    assert gate2.install_before(spec_c) == "identity"
    initial = FormalStageResult("C", "initial", "ADMITTED", "r", "g")
    with pytest.raises(PermissionError):
        gate2.final_drc(spec_c, initial, "translate_x")
    assert [call[0] for call in inner.calls] == ["install_before"]
    assert require_manifest(partial, "install_before") == partial
    with pytest.raises(PermissionError):
        require_manifest(None, "route")
    with pytest.raises(ValueError):
        AuthorizedRuntime(tampered, inner).install_before(spec_c)
    assert [call[0] for call in inner.calls] == ["install_before"]
    no_runtime = root / "no-runtime"
    result3 = run_formal_drs(prefix, registration, design,
                             _booking(prefix, no_runtime, manifest), manifest,
                             FormalPolicy(), None, FormalLedger(6), no_runtime)
    assert result3.stalled == 1 and result3.spent == 0


def test_formal_close_restore_replay_and_tamper(tmp_path: Path) -> None:
    root = tmp_path / "case"
    prefix, registration, design, manifest, _ = _world(root)
    runtime = FakeRuntime()
    ledger = FormalLedger(5)
    output = root / "run"
    result = run_formal_drs(prefix, registration, design,
                            _booking(prefix, output, manifest), manifest,
                            FormalPolicy(), runtime, ledger, output)
    assert result.supported == 1
    calls = len(runtime.calls)
    anchor = close_formal(output, prefix)
    assert anchor.formal is True and anchor.controlled is False
    restored = restore_formal(output / "anchor.json", prefix)
    assert restored.status == "SUPPORTED" and restored.counts["supported"] == 1
    assert restored.spent == 4 and restored.remaining == 1
    replay = replay_formal(output / "anchor.json", prefix)
    assert replay.ok is True and len(runtime.calls) == calls
    artifact = output / "ledger.json"
    original = artifact.read_bytes()
    artifact.write_bytes(original + b" ")
    assert replay_formal(output / "anchor.json", prefix).ok is False
    with pytest.raises(ValueError):
        restore_formal(output / "anchor.json", prefix)
    artifact.write_bytes(original)
    assert replay_formal(output / "anchor.json", prefix).ok is True
    assert select_formal_claim(prefix, registration, FormalPolicy(), design).status == "SELECTED"
    assert select_formal_claim(prefix, registration, FormalPolicy(),
                               replace(design, expected=("clean", "clean"))).status == "STALLED"
