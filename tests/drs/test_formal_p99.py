"""Formal P99 offline tests: parallel formal path with fake runtimes only."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.formal_booking import FormalLedger, book_pair
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    ClaimSource,
    FormalClaim,
    FormalDesign,
    FormalEvidence,
    FormalFreeze,
    FormalManifest,
    FormalPolicy,
    PairBooking,
    freeze_manifest,
)
from rsi_eda.drs.formal_run import (
    close_formal,
    replay_formal,
    restore_formal,
    restore_ledger,
    run_formal_drs,
)
from rsi_eda.drs.formal_runtime import (
    AuthorizedRuntime,
    FormalSideSpec,
    FormalStageResult,
    derive_formal_sides,
    require_manifest,
)
from rsi_eda.drs.formal_settlement import FormalLearn, settle_formal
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
from rsi_eda.memory.settlement import ReplayReport
from rsi_eda.wide.prefix import Prefix
from .test_settlement import REFS, TEXT, seeded

AUTH = "dev-approval"
TOOLS = ("install_before", "install_after", "route", "normalize", "sanity",
         "initial_drc", "final_drc", "g2")
_FIXED = ("gap", "roles", "connections", "permissions", "neighborhood", "interval")
_ARTIFACTS = {
    "C": (b"formal-initial-C", b"formal-final-C", b"formal-report-C"),
    "T": (b"formal-initial-T", b"formal-final-T", b"formal-report-T"),
}


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


@pytest.fixture(scope="module")
def base_p(tmp_path_factory: pytest.TempPathFactory) -> Prefix:
    root = tmp_path_factory.mktemp("basewide").resolve()
    p, _, _, _ = seeded(root)
    return p


def _formal_prefix(root: Path, p: Prefix, *,
                   proposals: dict[str, object] | None = None) -> FormalPrefix:
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "formal-prefix"
    folder.mkdir(exist_ok=True)
    ref = folder / "prefix.json"
    ref.write_bytes(p.ref.read_bytes())
    index: dict[str, object] = {"version": 1, "digest": p.digest, "prefix": str(ref)}
    if proposals is not None:
        index["proposals"] = proposals
    index_path = folder / "index.json"
    index_path.write_bytes(json.dumps(index, sort_keys=True).encode())
    return load_formal_prefix(ref, p.digest, _sha(index_path.read_bytes()))


def _manifest(prefix: FormalPrefix, registration_sha: str) -> FormalManifest:
    return freeze_manifest(AUTH, TOOLS, prefix.prefix.digest, prefix.index_sha,
                           registration_sha)


def _freeze(prefix: FormalPrefix, registration_sha: str,
            manifest: FormalManifest) -> FormalFreeze:
    state = prefix.prefix.state
    return FormalFreeze(
        prefix_digest=prefix.prefix.digest, index_sha=prefix.index_sha,
        commit=str(state["commit"]), snapshot=str(state["snapshot"]["sha256"]),
        registration_sha256=registration_sha, manifest_digest=manifest.digest,
        permits=(LearningPermit("dev", ("selection", "learn"), True),),
        authorization=AUTH)


def _design(*, expected: tuple[str, str] = ("violation", "clean"),
            initial: tuple[str, str] = ("violation", "violation"),
            pair_id: str = "p1", budget_drc: int = 4) -> FormalDesign:
    return FormalDesign(
        pair_id=pair_id, metric="margin", metrics=("margin", "hard"), variable="margin",
        fixed=_FIXED, actions=("translate_x",), rule_bundle="controlled",
        initial=initial, derived=("via_x", "gap"),
        action_map=(("C", "translate_x"), ("T", "translate_x")),
        criteria="final outcomes equal expected on both sides",
        measure=(6, 8), scope=Interval(6, 8), unit="dbu", tolerance=0,
        expected=expected, budget_drc=budget_drc)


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
           authorization: str = AUTH, scope: Interval = Interval(2, 8),
           source_seal: str = "dev", sealed: bool = True,
           rule_bundle: str = "controlled", action: str = "translate_x",
           metric: str = "margin") -> FormalClaim:
    return FormalClaim(
        claim_id=claim_id, origin=origin, prefix=prefix.binding(),
        source=ClaimSource(source_seal, "p1", "e" * 64, "development", sealed),
        proposition=proposition, metric=metric, rule_bundle=rule_bundle,
        layer=1, roles=("left", "right"), scope=scope, action=action,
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
    state = prefix.prefix.state
    return PairBooking(
        pair_id=pair_id, claim_id=claim_id,
        base_commit=str(state["commit"]) if base_commit is None else base_commit,
        base_snapshot=str(state["snapshot"]["sha256"]) if base_snapshot is None
        else base_snapshot,
        block="block-1", inputs=("input-1",), required_drc=required_drc,
        repeat=repeat, seed=7, manifest=manifest.digest, output=str(output))


@dataclass(frozen=True)
class _World:
    prefix: FormalPrefix
    registration: ClaimRegistration
    design: FormalDesign
    manifest: FormalManifest
    freeze: FormalFreeze
    claim: FormalClaim


def _world(root: Path, base: Prefix, *, policy: FormalPolicy | None = None,
           claims: tuple[FormalClaim, ...] | None = None,
           design: FormalDesign | None = None,
           prefix: FormalPrefix | None = None) -> _World:
    policy = policy or FormalPolicy()
    prefix = prefix or _formal_prefix(root, base)
    evidence = _evidence(root)
    items = claims if claims is not None else (_claim(prefix, evidence),)
    path = _write_registration(root / "claims.json", items)
    registration = load_claim_registration(path, prefix, policy)
    from rsi_eda.drs.formal_source import registration_digest

    reg_digest = registration_digest(registration)
    manifest = _manifest(prefix, reg_digest)
    freeze = _freeze(prefix, reg_digest, manifest)
    return _World(prefix, registration, design or _design(), manifest, freeze,
                  registration.claims[0])


def _validation(registration_digest: str) -> tuple[IndependentCase, ...]:
    return (
        IndependentCase("hit", True, True, True, False, True, True, family="fam-hit",
                        registration=registration_digest, required=("spacing",),
                        observations=("spacing", "endpoints")),
        IndependentCase("excluded", False, True, False, True, True, True,
                        family="fam-excl", registration=registration_digest,
                        required=("spacing",),
                        observations=("spacing", "endpoints")),
    )


class FakeRuntime:
    """Recorded offline formal runtime; never touches a real tool."""

    def __init__(self, *, outcomes: tuple[str, str] = ("violation", "clean"),
                 g2: tuple[str, str] = ("ADVANCE", "ADVANCE"),
                 final_fail: str = "", initial_fail: str = "",
                 confound: bool = False, bad_action: bool = False,
                 interrupt: str = "", install_diff: str = "",
                 sanity_fail: str = "", initial_report_empty: str = "",
                 initial_outcomes: tuple[str, str] = ("violation", "violation"),
                 rule_bundle: str = "controlled", unit: str = "dbu",
                 new_via: bool | None = None, tamper: Path | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.outcomes = outcomes
        self.g2s = g2
        self.final_fail = final_fail
        self.initial_fail = initial_fail
        self.confound = confound
        self.bad_action = bad_action
        self.interrupt = interrupt
        self.install_diff = install_diff
        self.sanity_fail = sanity_fail
        self.initial_report_empty = initial_report_empty
        self.initial_outcomes = initial_outcomes
        self.rule_bundle = rule_bundle
        self.unit = unit
        self.new_via = new_via
        self.tamper = tamper

    def install_before(self, request: FormalSideSpec) -> str:
        self.calls.append(("install_before", request.side))
        return "identity"

    def install_after(self, request: FormalSideSpec) -> str:
        self.calls.append(("install_after", request.side))
        return "other" if request.side == self.install_diff else "identity"

    def route(self, request: FormalSideSpec) -> str:
        self.calls.append(("route", request.side))
        return "routed"

    def normalize(self, request: FormalSideSpec) -> str:
        self.calls.append(("normalize", request.side))
        return "normalized"

    def sanity(self, request: FormalSideSpec) -> str:
        self.calls.append(("sanity", request.side))
        return "dirty" if request.side == self.sanity_fail else "clean"

    def initial_drc(self, request: FormalSideSpec) -> FormalStageResult:
        self.calls.append(("initial_drc", request.side))
        index = 0 if request.side == "C" else 1
        if self.tamper is not None and request.side == "C":
            self.tamper.write_bytes(self.tamper.read_bytes() + b"drift")
        if self.initial_fail == request.side:
            return FormalStageResult(
                request.side, "initial", "REJECTED", _sha(b"start-rejected"),
                _sha(b"start-rejected"), outcome=self.initial_outcomes[index],
                rule_bundle=self.rule_bundle, unit=self.unit, measure=(6, 8),
                reason="markers_unexpected")
        report = "" if self.initial_report_empty == request.side else _sha(
            b"start-report-" + request.side.encode())
        return FormalStageResult(
            request.side, "initial", "ADMITTED", report,
            _sha(_ARTIFACTS[request.side][0]), outcome=self.initial_outcomes[index],
            rule_bundle=self.rule_bundle, unit=self.unit, measure=(6, 8))

    def final_drc(self, request: FormalSideSpec, initial: FormalStageResult,
                  action: str) -> FormalStageResult:
        self.calls.append(("final_drc", request.side))
        if self.interrupt == request.side:
            raise KeyboardInterrupt("offline interrupt")
        if self.final_fail == request.side:
            raise TimeoutError("offline timeout")
        index = 0 if request.side == "C" else 1
        action_digest = _sha(b"wrong-action") if self.bad_action else _sha(action.encode())
        new_via = (self.new_via if self.new_via is not None
                   else bool(index == 1 and self.outcomes[1] == "violation"))
        return FormalStageResult(
            request.side, "final", "REPORTED",
            _sha(_ARTIFACTS[request.side][2]), _sha(_ARTIFACTS[request.side][1]),
            action_digest=action_digest, hard_status="PASSED",
            outcome=self.outcomes[index], rule_bundle=self.rule_bundle,
            unit=self.unit, measure=(6, 8), new_via=new_via,
            confounded=self.confound)

    def g2(self, request: FormalSideSpec, initial: FormalStageResult,
           final: FormalStageResult) -> str:
        self.calls.append(("g2", request.side))
        return self.g2s[0 if request.side == "C" else 1]


def test_formal_prefix_requires_accepted_p(tmp_path: Path, base_p: Prefix) -> None:
    folder = tmp_path / "formal-p"
    folder.mkdir()
    ref = folder / "prefix.json"
    ref.write_bytes(base_p.ref.read_bytes())
    index = folder / "index.json"
    index.write_text(json.dumps({"version": 1, "digest": base_p.digest,
                                 "prefix": str(ref)}))
    index_sha = _sha(index.read_bytes())
    loaded = load_formal_prefix(ref, base_p.digest, index_sha)
    assert loaded.prefix.digest == base_p.digest
    assert loaded.binding().digest == base_p.digest
    assert loaded.binding().index_sha == index_sha
    with pytest.raises(ValueError):
        load_formal_prefix(ref, base_p.digest, "0" * 64)
    with pytest.raises(ValueError):
        load_formal_prefix(ref, "0" * 64, index_sha)
    with pytest.raises(ValueError):
        load_formal_prefix(base_p.ref, base_p.digest, index_sha)
    link = tmp_path / "link-prefix.json"
    link.symlink_to(ref)
    with pytest.raises(ValueError):
        load_formal_prefix(link, base_p.digest, index_sha)
    bad = tmp_path / "bad"
    bad.mkdir()
    bad_ref = bad / "prefix.json"
    bad_ref.write_bytes(base_p.ref.read_bytes() + b" ")
    bad_index = bad / "index.json"
    bad_index.write_text(json.dumps({"version": 1, "digest": base_p.digest,
                                     "prefix": str(bad_ref)}))
    with pytest.raises(ValueError):
        load_formal_prefix(bad_ref, base_p.digest, _sha(bad_index.read_bytes()))
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    (tampered / "prefix.json").write_bytes(base_p.ref.read_bytes())
    ti = tampered / "index.json"
    ti.write_text(json.dumps({"version": 1, "digest": base_p.digest,
                              "prefix": str(tampered / "prefix.json")}))
    good_sha = _sha(ti.read_bytes())
    ti.write_bytes(ti.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load_formal_prefix(tampered / "prefix.json", base_p.digest, good_sha)


def test_formal_v8_shape_prefix_stalls_before_runtime(tmp_path: Path,
                                                       base_p: Prefix) -> None:
    prefix = _formal_prefix(tmp_path, base_p, proposals={
        "w-000001": {"operation": "no_update", "claims": []},
        "w-000002": {"operation": "dispute", "claims": []},
    })
    facts = prefix_claim_facts(prefix)
    assert facts["queues_claims"] == 0
    assert facts["queues_disputes"] == 0
    assert facts["proposal_claims"] == 0
    runtime = FakeRuntime()
    ledger = FormalLedger(10)
    design = _design()
    output = tmp_path / "stalled"
    from rsi_eda.drs.formal_source import registration_digest

    empty_digest = registration_digest(ClaimRegistration(1, ()))
    manifest = _manifest(prefix, empty_digest)
    freeze = _freeze(prefix, empty_digest, manifest)
    booking = _booking(prefix, output, manifest)
    result = run_formal_drs(prefix, None, design, booking, manifest, FormalPolicy(),
                            runtime, ledger, output, freeze=freeze)
    assert result.planned == 0 and result.stalled == 1 and result.valid == 0
    assert result.spent == 0 and result.remaining == 10 and result.held == 0
    assert ledger.remaining == 10 and ledger.held == 0 and ledger.spent == 0
    assert runtime.calls == []
    assert result.formal is True and result.controlled is False
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["counts"]["stalled"] == 1
    assert row["verdict"]["status"] == "STALLED"
    assert any("eligible claim" in item for item in result.reasons)


def test_formal_claim_registration_schema_and_freeze(tmp_path: Path,
                                                      base_p: Prefix) -> None:
    prefix = _formal_prefix(tmp_path, base_p)
    evidence = _evidence(tmp_path)
    claim = _claim(prefix, evidence)
    path = _write_registration(tmp_path / "claims.json", (claim,))
    registration = load_claim_registration(path, prefix, FormalPolicy())
    assert registration.version == 1
    assert registration.claims == (claim,)
    base = json.loads(path.read_bytes())

    def write(node: dict[str, Any]) -> Path:
        out = tmp_path / "bad-claims.json"
        out.write_bytes(json.dumps(node, sort_keys=True).encode())
        return out

    duplicate = json.loads(json.dumps(base))
    duplicate["claims"] = [base["claims"][0], base["claims"][0]]
    with pytest.raises(ValueError):
        load_claim_registration(write(duplicate), prefix, FormalPolicy())

    def changed(mutate: Callable[[dict[str, Any]], None]) -> Path:
        node: dict[str, Any] = json.loads(json.dumps(base))
        mutate(node["claims"][0])
        return write(node)

    def set_key(key: str, value: object) -> Callable[[dict[str, Any]], None]:
        def apply(item: dict[str, Any]) -> None:
            item[key] = value
        return apply

    for mutation in (
        set_key("prefix", {**base["claims"][0]["prefix"], "commit": "f" * 64}),
        set_key("origin", "acceptance"),
        set_key("source", {**base["claims"][0]["source"], "split": "evaluation"}),
        set_key("source", {**base["claims"][0]["source"], "sealed": False}),
        set_key("source", {**base["claims"][0]["source"], "input_digest": "short"}),
        set_key("permits", []),
        set_key("proposition", ""),
        set_key("proposition", "does this clear spacing?"),
        set_key("opening_revision", None),
        set_key("experience_id", None),
        set_key("evidence", [{"path": base["claims"][0]["evidence"][0]["path"],
                              "sha256": "0" * 64}]),
        set_key("evidence", [{"path": str(tmp_path / "missing.json"),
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
    sub = _claim(prefix, evidence, opening_revision=None, experience_id=None,
                 authorization="readd-approved")
    with pytest.raises(ValueError):
        load_claim_registration(_write_registration(tmp_path / "sub.json", (sub,)),
                                prefix, FormalPolicy(allow_add=True))
    loaded = load_claim_registration(add_path, prefix, FormalPolicy(allow_add=True))
    assert loaded.claims[0].opening_revision is None
    with pytest.raises(ValueError):
        load_claim_registration(path, prefix, FormalPolicy(),
                                expected_sha256="0" * 64)
    selection = select_formal_claim(prefix, ClaimRegistration(1, ()), FormalPolicy())
    assert selection.status == "STALLED" and "eligible claim" in selection.missing


def test_formal_design_requires_section_331_fields(tmp_path: Path,
                                                    base_p: Prefix) -> None:
    design = _design()
    design.validate()
    variants = (
        replace(design, rule_bundle=""),
        replace(design, derived=()),
        replace(design, derived=("margin",)),
        replace(design, action_map=(("C", "translate_x"), ("T", "move_left"))),
        replace(design, action_map=(("C", "translate_x"),)),
        replace(design, criteria="x"),
        replace(design, measure=(9, 6)),
        replace(design, initial=("clean", "other")),
        replace(design, budget_drc=5),
        replace(design, expected=cast(tuple[str, str], ("clean",))),
    )
    for bad in variants:
        with pytest.raises(ValueError):
            bad.validate()
    world = _world(tmp_path, base_p)
    for bad_design in (
        replace(world.design, rule_bundle="other"),
        replace(world.design, actions=("move_left",),
                action_map=(("C", "move_left"), ("T", "move_left"))),
        replace(world.design, expected=("clean", "clean")),
        replace(world.design, scope=Interval(7, 9)),
        replace(world.design, metric="hard", metrics=("hard",)),
    ):
        bad_design.validate()
        selection = select_formal_claim(world.prefix, world.registration,
                                        FormalPolicy(), bad_design)
        assert selection.status == "STALLED"
    with pytest.raises(ValueError):
        FormalPolicy(required_drc=5).validate()
    with pytest.raises(ValueError):
        FormalPolicy(required_drc=3).validate()


def test_formal_booking_requires_four_drc_and_exclusive_output(tmp_path: Path,
                                                               base_p: Prefix) -> None:
    world = _world(tmp_path, base_p)
    policy = FormalPolicy()
    prefix, registration, manifest = world.prefix, world.registration, world.manifest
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
    other = _manifest(prefix, "f" * 64)
    mismatch = book_pair(registration, _booking(prefix, tmp_path / "out-5", manifest),
                         other, policy, FormalLedger(8), prefix=prefix)
    assert mismatch.reason == "manifest mismatch"
    binding = book_pair(registration,
                        _booking(prefix, tmp_path / "out-5b", other),
                        other, policy, FormalLedger(8), prefix=prefix)
    assert binding.reason == "manifest binding mismatch"
    no_manifest = book_pair(registration, _booking(prefix, tmp_path / "out-6", manifest),
                            None, policy, FormalLedger(8), prefix=prefix)
    assert no_manifest.reason == "missing formal manifest"
    wrong_digest = FormalManifest(manifest.authorization, manifest.tools,
                                  manifest.prefix_digest, manifest.index_sha,
                                  manifest.registration_sha256, "0" * 64)
    assert book_pair(registration, _booking(prefix, tmp_path / "out-6b", manifest),
                     wrong_digest, policy, FormalLedger(8),
                     prefix=prefix).reason.startswith("invalid formal manifest")
    rule = book_pair(registration,
                     _booking(prefix, tmp_path / "out-7", manifest, required_drc=5),
                     manifest, policy, FormalLedger(8), prefix=prefix)
    assert rule.reason == "budget rule mismatch"
    base = book_pair(registration,
                     _booking(prefix, tmp_path / "out-8", manifest, base_commit="f" * 64),
                     manifest, policy, FormalLedger(8), prefix=prefix)
    assert base.reason == "base version mismatch"
    mixed_ledger = FormalLedger(8)
    mixed_ledger.registration = "a" * 64
    mixed = book_pair(registration, _booking(prefix, tmp_path / "out-9", manifest),
                      manifest, policy, mixed_ledger, prefix=prefix)
    assert mixed.reason == "mixed formal registrations"
    published_ledger = FormalLedger(8)
    published_ledger.record_publication("old", "b" * 64)
    barrier = book_pair(registration, _booking(prefix, tmp_path / "out-10", manifest),
                        manifest, policy, published_ledger, prefix=prefix)
    assert barrier.reason == "prior publication requires a new accepted P"


def test_formal_flow_supported_two_g1_four_reports(tmp_path: Path,
                                                   base_p: Prefix) -> None:
    world = _world(tmp_path, base_p)
    runtime = FakeRuntime(outcomes=("violation", "clean"))
    ledger = FormalLedger(6)
    output = tmp_path / "run"
    booking = _booking(world.prefix, output, world.manifest)
    from rsi_eda.drs.formal_source import registration_digest

    reg_digest = registration_digest(world.registration)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, booking, world.manifest,
        FormalPolicy(), runtime, ledger, output, freeze=world.freeze,
        validation=_validation(reg_digest), published=("evt-1",),
        touched=("devfam",), rescore=lambda rows: f"re-scored:{len(rows)}")
    assert result.formal is True and result.controlled is False
    assert result.planned == result.valid == result.supported == 1
    assert result.refuted == result.inconclusive == result.invalid == result.stalled == 0
    assert result.confounded == 0 and result.spent == 4 and result.remaining == 2
    assert result.held == 0 and ledger.spent == 4 and ledger.held == 0
    assert result.receipt is None and result.pending == "" and not result.published
    assert result.check is not None and result.check.passed
    assert result.check.frozen_digest == reg_digest
    assert result.check.rescore == "re-scored:2"
    assert result.hits == ("hit",) and result.excluded == ("excluded",)
    assert result.usage["drc"] == 4 and result.usage["api"] == 0
    drc = [call for call in runtime.calls if call[0] in ("initial_drc", "final_drc")]
    assert drc == [("initial_drc", "C"), ("initial_drc", "T"),
                   ("final_drc", "C"), ("final_drc", "T")]
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert set(row["stages"]) == {"C", "T"}
    assert row["ledger"]["spent"] == 4 and row["ledger"]["held"] == 0
    assert row["ledger"]["remaining"] == 2
    assert row["ledger"]["resources"]["drc"] == 4
    assert row["ledger"]["by_stage"] == {"initial": 2, "final": 2}
    assert row["ledger"]["by_side"] == {"C": 2, "T": 2}
    assert len(row["ledger"]["charges"]) == 4
    assert row["verdict"]["status"] == "SUPPORTED"
    reports = row["verdict"]["reports"]
    assert len(reports) == 4 and all(reports)
    assert row["verdict"]["reports"][0] == _sha(b"start-report-C")
    assert row["verdict"]["reports"][1] == _sha(b"start-report-T")
    assert row["verdict"]["reports"][2] == _sha(_ARTIFACTS["C"][2])
    assert row["verdict"]["reports"][3] == _sha(_ARTIFACTS["T"][2])


def test_formal_flow_refuted_without_learn(tmp_path: Path, base_p: Prefix) -> None:
    world = _world(tmp_path, base_p)
    runtime = FakeRuntime(outcomes=("violation", "violation"),
                          g2=("ADVANCE", "REJECTED"))
    ledger = FormalLedger(5)
    output = tmp_path / "refuted"
    booking = _booking(world.prefix, output, world.manifest)
    result = run_formal_drs(world.prefix, world.registration, world.design, booking,
                            world.manifest, FormalPolicy(), runtime, ledger, output,
                            freeze=world.freeze)
    assert result.refuted == result.valid == 1 and result.supported == 0
    assert result.pending == "no approved Learn input" and result.receipt is None
    assert result.spent == 4 and result.remaining == 1 and result.held == 0
    assert any("refuted" in reason for reason in result.reasons)
    row = json.loads(result.index.read_bytes())
    assert len(row["verdict"]["reports"]) == 4


def test_formal_missing_side_report_and_no_rerun(tmp_path: Path,
                                                 base_p: Prefix) -> None:
    case = tmp_path / "final"
    world = _world(case, base_p)
    runtime = FakeRuntime(final_fail="T")
    ledger = FormalLedger(7)
    output = case / "run"
    booking = _booking(world.prefix, output, world.manifest)
    result = run_formal_drs(world.prefix, world.registration, world.design, booking,
                            world.manifest, FormalPolicy(), runtime, ledger, output,
                            freeze=world.freeze)
    assert result.planned == result.invalid == 1 and result.valid == 0
    assert result.spent == 4 and result.remaining == 3 and result.held == 0
    assert any("T:final_report" in reason for reason in result.reasons)
    assert [call[0] for call in runtime.calls].count("final_drc") == 2
    assert [call[0] for call in runtime.calls].count("initial_drc") == 2
    case2 = tmp_path / "initial"
    world2 = _world(case2, base_p)
    runtime2 = FakeRuntime(initial_fail="T")
    ledger2 = FormalLedger(7)
    output2 = case2 / "run"
    booking2 = _booking(world2.prefix, output2, world2.manifest)
    result2 = run_formal_drs(world2.prefix, world2.registration, world2.design,
                             booking2, world2.manifest, FormalPolicy(), runtime2,
                             ledger2, output2, freeze=world2.freeze)
    assert result2.planned == result2.invalid == 1 and result2.valid == 0
    assert result2.spent == 2 and result2.remaining == 5 and result2.held == 0
    assert ledger2.held == 0 and ledger2.remaining == 5
    assert "T:g1:REJECTED:markers_unexpected" in result2.reasons
    assert [call[0] for call in runtime2.calls].count("final_drc") == 0
    row = json.loads(result2.index.read_bytes())
    assert row["stages"]["T"]["final"]["reason"] == "not_run"
    assert row["ledger"]["remaining"] == 5 and row["held"] == 0


def test_formal_prepare_failure_does_not_call_or_charge(tmp_path: Path,
                                                        base_p: Prefix) -> None:
    world = _world(tmp_path, base_p)
    for name, runtime in (("install", FakeRuntime(install_diff="T")),
                          ("sanity", FakeRuntime(sanity_fail="C"))):
        ledger = FormalLedger(7)
        output = tmp_path / ("run-" + name)
        booking = _booking(world.prefix, output, world.manifest)
        result = run_formal_drs(world.prefix, world.registration, world.design,
                                booking, world.manifest, FormalPolicy(), runtime,
                                ledger, output, freeze=world.freeze)
        assert result.invalid == 1 and result.valid == 0
        assert result.spent == 0 and result.remaining == 7 and result.held == 0
        assert all(call[0] not in ("initial_drc", "final_drc") for call in runtime.calls)
        assert any("prepare_failed" in reason or "install_identity" in reason
                   or "sanity" in reason for reason in result.reasons)


def test_formal_empty_initial_report_is_invalid(tmp_path: Path,
                                                base_p: Prefix) -> None:
    world = _world(tmp_path, base_p)
    runtime = FakeRuntime(initial_report_empty="C")
    ledger = FormalLedger(6)
    output = tmp_path / "run"
    booking = _booking(world.prefix, output, world.manifest)
    result = run_formal_drs(world.prefix, world.registration, world.design, booking,
                            world.manifest, FormalPolicy(), runtime, ledger, output,
                            freeze=world.freeze)
    assert result.invalid == 1 and result.valid == 0 and result.supported == 0
    assert "C:initial_report" in result.reasons
    row = json.loads(result.index.read_bytes())
    assert row["verdict"]["status"] == "INVALID"
    assert row["verdict"]["reports"][0] == ""


def test_formal_g2_unverified_is_invalid_and_confounded_inconclusive(
        tmp_path: Path, base_p: Prefix) -> None:
    case = tmp_path / "g2"
    world = _world(case, base_p)
    runtime = FakeRuntime(g2=("ADVANCE", "UNVERIFIED"))
    ledger = FormalLedger(6)
    output = case / "run"
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            _booking(world.prefix, output, world.manifest),
                            world.manifest, FormalPolicy(), runtime, ledger, output,
                            freeze=world.freeze)
    assert result.invalid == 1 and result.inconclusive == 0 and result.valid == 0
    assert "T:g2:UNVERIFIED" in result.reasons
    case2 = tmp_path / "confounded"
    world2 = _world(case2, base_p)
    runtime2 = FakeRuntime(confound=True)
    ledger2 = FormalLedger(6)
    output2 = case2 / "run"
    result2 = run_formal_drs(world2.prefix, world2.registration, world2.design,
                             _booking(world2.prefix, output2, world2.manifest),
                             world2.manifest, FormalPolicy(), runtime2, ledger2,
                             output2, freeze=world2.freeze)
    assert result2.inconclusive == 1 and result2.confounded == 1 and result2.valid == 0
    assert any("C:confounded" in reason for reason in result2.reasons)
    case3 = tmp_path / "action"
    world3 = _world(case3, base_p)
    runtime3 = FakeRuntime(bad_action=True)
    ledger3 = FormalLedger(6)
    output3 = case3 / "run"
    result3 = run_formal_drs(world3.prefix, world3.registration, world3.design,
                             _booking(world3.prefix, output3, world3.manifest),
                             world3.manifest, FormalPolicy(), runtime3, ledger3,
                             output3, freeze=world3.freeze)
    assert result3.invalid == 1 and result3.valid == 0
    assert any("action_binding" in reason for reason in result3.reasons)
    case4 = tmp_path / "definition"
    world4 = _world(case4, base_p)
    runtime4 = FakeRuntime(unit="DBU")
    ledger4 = FormalLedger(6)
    output4 = case4 / "run"
    result4 = run_formal_drs(world4.prefix, world4.registration, world4.design,
                             _booking(world4.prefix, output4, world4.manifest),
                             world4.manifest, FormalPolicy(), runtime4, ledger4,
                             output4, freeze=world4.freeze)
    assert result4.invalid == 1 and result4.valid == 0
    assert any("definition" in reason for reason in result4.reasons)
    case5 = tmp_path / "state"
    world5 = _world(case5, base_p)
    runtime5 = FakeRuntime(initial_outcomes=("clean", "violation"))
    ledger5 = FormalLedger(6)
    output5 = case5 / "run"
    result5 = run_formal_drs(world5.prefix, world5.registration, world5.design,
                             _booking(world5.prefix, output5, world5.manifest),
                             world5.manifest, FormalPolicy(), runtime5, ledger5,
                             output5, freeze=world5.freeze)
    assert result5.invalid == 1 and result5.valid == 0
    assert "C:initial_state" in result5.reasons


def test_formal_claim_booking_and_design_binding_probes(tmp_path: Path,
                                                         base_p: Prefix) -> None:
    prefix = _formal_prefix(tmp_path, base_p)
    evidence = _evidence(tmp_path)
    first = _claim(prefix, evidence, claim_id="claim-1")
    second = _claim(prefix, evidence, claim_id="claim-2",
                    proposition="translate_x removes spacing without overlap")
    reg_path = _write_registration(tmp_path / "claims.json", (first, second))
    registration = load_claim_registration(reg_path, prefix, FormalPolicy())
    from rsi_eda.drs.formal_source import registration_digest

    reg_digest = registration_digest(registration)
    design = _design(pair_id="p1")
    manifest = _manifest(prefix, reg_digest)
    freeze = _freeze(prefix, reg_digest, manifest)
    runtime = FakeRuntime()
    ledger = FormalLedger(6)
    output = tmp_path / "mismatch"
    booking = _booking(prefix, output, manifest, claim_id="claim-2")
    result = run_formal_drs(prefix, registration, design, booking, manifest,
                            FormalPolicy(), runtime, ledger, output, freeze=freeze)
    assert result.stalled == 1 and result.planned == 1 and result.spent == 0
    assert "booking claim mismatch" in result.reasons
    assert runtime.calls == [] and ledger.held == 0
    output2 = tmp_path / "pair-mismatch"
    booking2 = _booking(prefix, output2, manifest, pair_id="p2")
    result2 = run_formal_drs(prefix, registration, design, booking2, manifest,
                             FormalPolicy(), runtime, ledger, output2, freeze=freeze)
    assert result2.stalled == 1 and "design pair mismatch" in result2.reasons
    assert runtime.calls == [] and ledger.spent == 0
    output3 = tmp_path / "settle-mismatch"
    mismatched = replace(booking, claim_id="claim-2", output=str(output3))
    stages = (
        (FormalStageResult("C", "initial", "ADMITTED", "r", "g"),
         FormalStageResult("C", "final", "REPORTED", "r2", "g2")),
        (FormalStageResult("T", "initial", "ADMITTED", "r3", "g3"),
         FormalStageResult("T", "final", "REPORTED", "r4", "g4")),
    )
    from rsi_eda.drs.formal_model import FormalVerdict

    with pytest.raises(ValueError):
        settle_formal(prefix=prefix, claim=first, design=design, booking=mismatched,
                      plan_identity="identity", verdict=FormalVerdict("REFUTED"),
                      stages=stages, learn=cast(FormalLearn, None), output=output3,
                      freeze=freeze, manifest=manifest)


def test_formal_manifest_tools_gate_and_freeze_checks(tmp_path: Path,
                                                       base_p: Prefix) -> None:
    root = tmp_path / "case"
    world = _world(root, base_p)
    runtime = FakeRuntime()
    ledger = FormalLedger(6)
    output = root / "partial"
    partial = freeze_manifest(AUTH, ("install_before",), world.prefix.prefix.digest,
                              world.prefix.index_sha,
                              world.freeze.registration_sha256)
    partial_freeze = replace(world.freeze, manifest_digest=partial.digest)
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            _booking(world.prefix, output, partial), partial,
                            FormalPolicy(), runtime, ledger, output,
                            freeze=partial_freeze)
    assert result.stalled == 1 and result.planned == 1 and result.spent == 0
    assert "manifest tools missing" in result.reasons[0]
    assert runtime.calls == [] and ledger.held == 0
    output2 = root / "no-manifest"
    result2 = run_formal_drs(world.prefix, world.registration, world.design,
                             _booking(world.prefix, output2, world.manifest), None,
                             FormalPolicy(), runtime, ledger, output2,
                             freeze=world.freeze)
    assert result2.stalled == 1 and runtime.calls == [] and result2.spent == 0
    tampered = FormalManifest(world.manifest.authorization, world.manifest.tools,
                              world.manifest.prefix_digest,
                              world.manifest.index_sha,
                              world.manifest.registration_sha256, "0" * 64)
    output3 = root / "tampered"
    result3 = run_formal_drs(world.prefix, world.registration, world.design,
                             _booking(world.prefix, output3, world.manifest),
                             tampered, FormalPolicy(), runtime, ledger, output3,
                             freeze=world.freeze)
    assert result3.stalled == 1 and runtime.calls == []
    output4 = root / "no-runtime"
    result4 = run_formal_drs(world.prefix, world.registration, world.design,
                             _booking(world.prefix, output4, world.manifest),
                             world.manifest, FormalPolicy(), None, FormalLedger(6),
                             output4, freeze=world.freeze)
    assert result4.stalled == 1 and result4.spent == 0
    wrong_reg = replace(world.freeze, registration_sha256="0" * 64)
    with pytest.raises(ValueError, match="registration differs from freeze"):
        run_formal_drs(world.prefix, world.registration, world.design,
                       _booking(world.prefix, root / "wrong-freeze",
                                world.manifest), world.manifest, FormalPolicy(),
                       runtime, ledger, root / "wrong-freeze", freeze=wrong_reg)
    wrong_index = replace(world.freeze, index_sha="0" * 64)
    with pytest.raises(ValueError):
        run_formal_drs(world.prefix, world.registration, world.design,
                       _booking(world.prefix, root / "wrong-index",
                                world.manifest), world.manifest, FormalPolicy(),
                       runtime, ledger, root / "wrong-index", freeze=wrong_index)
    wrong_permit = replace(
        world.freeze,
        permits=(LearningPermit("other", ("selection", "learn"), True),))
    with pytest.raises(ValueError, match="not approved"):
        run_formal_drs(world.prefix, world.registration, world.design,
                       _booking(world.prefix, root / "wrong-permit",
                                world.manifest), world.manifest, FormalPolicy(),
                       runtime, ledger, root / "wrong-permit", freeze=wrong_permit)
    wrong_auth = replace(world.freeze, authorization="other-approval")
    with pytest.raises(ValueError, match="authorization"):
        run_formal_drs(world.prefix, world.registration, world.design,
                       _booking(world.prefix, root / "wrong-auth",
                                world.manifest), world.manifest, FormalPolicy(),
                       runtime, ledger, root / "wrong-auth", freeze=wrong_auth)
    other_manifest = freeze_manifest(AUTH, TOOLS, world.prefix.prefix.digest,
                                     world.prefix.index_sha,
                                     world.freeze.registration_sha256)
    mismatch_manifest = freeze_manifest("different", TOOLS,
                                        world.prefix.prefix.digest,
                                        world.prefix.index_sha,
                                        world.freeze.registration_sha256)
    output5 = root / "manifest-freeze"
    result5 = run_formal_drs(world.prefix, world.registration, world.design,
                             _booking(world.prefix, output5, mismatch_manifest),
                             mismatch_manifest, FormalPolicy(), runtime, ledger,
                             output5, freeze=world.freeze)
    assert result5.stalled == 1 and runtime.calls == []
    output6 = root / "overlap"
    with pytest.raises(ValueError, match="overlaps input memory"):
        memory_out = Path(str(world.prefix.prefix.state["memory"])) / "nested"
        bad_booking = replace(_booking(world.prefix, output6, world.manifest),
                              output=str(memory_out))
        run_formal_drs(world.prefix, world.registration, world.design, bad_booking,
                       world.manifest, FormalPolicy(), runtime, ledger, memory_out,
                       freeze=world.freeze)
    assert not output6.exists()


def test_formal_evidence_drift_is_invalid(tmp_path: Path, base_p: Prefix) -> None:
    root = tmp_path / "case"
    world = _world(root, base_p)
    evidence_path = Path(world.claim.evidence[0].path)
    runtime = FakeRuntime(tamper=evidence_path)
    ledger = FormalLedger(6)
    output = root / "run"
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            _booking(world.prefix, output, world.manifest),
                            world.manifest, FormalPolicy(), runtime, ledger, output,
                            freeze=world.freeze)
    assert result.invalid == 1 and result.valid == 0 and result.supported == 0
    assert "frozen evidence changed" in result.pending
    row = json.loads(result.index.read_bytes())
    assert row["verdict"]["status"] == "INVALID"


def test_formal_independent_validation_hits_excludes_and_isolation() -> None:
    digest = "a" * 64

    def case(name: str, retain: bool, *, family: str = "fam", old_hit: bool = True,
             new_hit: bool | None = None, new_excluded: bool | None = None,
             observed: bool = True, isolated: bool = True,
             registration: str | None = None, required: tuple[str, ...] = (),
             observations: tuple[str, ...] = ()) -> IndependentCase:
        return IndependentCase(
            name, retain, old_hit,
            (retain if new_hit is None else new_hit),
            (False if retain else True) if new_excluded is None else new_excluded,
            observed, isolated, family,
            registration=digest if registration is None else registration,
            required=required, observations=observations)

    cases = (case("hit", True, family="f1"), case("excluded", False, family="f2"))
    good = check_independent(cases, registration_digest=digest, frozen_digest=digest,
                             published=("evt-1",), touched_families=("devfam",))
    assert good.passed and good.rescore == "not_applicable"
    assert good.frozen_digest == digest
    assert [row.reason for row in good.rows] == ["", ""]
    scored = check_independent(cases, registration_digest=digest, frozen_digest=digest,
                               published=("evt-1",),
                               rescore=lambda rows: f"scored:{len(rows)}")
    assert scored.rescore == "scored:2"
    broken_rescore = check_independent(
        cases, registration_digest=digest, frozen_digest=digest,
        published=("evt-1",),
        rescore=lambda rows: (_ for _ in ()).throw(RuntimeError("bad score")))
    assert not broken_rescore.passed and "error" in broken_rescore.rescore
    changed = check_independent(cases, registration_digest=digest,
                                frozen_digest="b" * 64, published=("evt-1",))
    assert not changed.passed
    assert all("registration digest changed" in row.reason for row in changed.rows)
    duplicate = check_independent(cases, registration_digest=digest,
                                  frozen_digest=digest, published=("evt-1", "evt-1"))
    assert not duplicate.passed
    assert all("duplicate publication" in row.reason for row in duplicate.rows)
    empty_family = check_independent(
        (case("hit", True, family=""), case("excluded", False, family="f2")),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not empty_family.passed and empty_family.rows[0].reason == "missing family"
    bad_case_reg = check_independent(
        (case("hit", True, registration="c" * 64), cases[1]),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not bad_case_reg.passed
    assert bad_case_reg.rows[0].reason == "case registration mismatch"
    missing_obs = check_independent(
        (case("hit", True, required=("spacing",), observations=()),
         cases[1]), registration_digest=digest, frozen_digest=digest,
        published=("evt-1",))
    assert not missing_obs.passed
    assert missing_obs.rows[0].reason == "observations incomplete"
    unobserved = check_independent(
        (case("hit", True, observed=False), cases[1]),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not unobserved.passed
    assert "observations incomplete" in unobserved.rows[0].reason
    foreign = check_independent(
        (case("hit", True, family="devfam"), cases[1]),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",),
        touched_families=("devfam",))
    assert not foreign.passed and foreign.rows[0].reason == "not independent"
    wrong_retain = check_independent(
        (case("hit", True, new_excluded=True), cases[1]),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not wrong_retain.passed
    assert wrong_retain.rows[0].reason == "scope not reproduced"
    wrong_exclude = check_independent(
        (cases[0], case("excluded", False, new_hit=True, new_excluded=False)),
        registration_digest=digest, frozen_digest=digest, published=("evt-1",))
    assert not wrong_exclude.passed
    assert wrong_exclude.rows[1].reason == "scope not reproduced"
    duplicated_name = check_independent(
        (cases[0], case("hit", False, family="f3")),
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
    freeze: FormalFreeze
    claim: FormalClaim
    booking: PairBooking
    runtime: FakeRuntime
    learn: FormalLearn
    output: Path
    policy: FormalPolicy


def _seeded_formal(root: Path, *, outcomes: tuple[str, str],
                   g2s: tuple[str, str], new_via: bool | None = None
                   ) -> _SeededFormal:
    root.mkdir(parents=True, exist_ok=True)
    p, _, spolicy, revision = seeded(root)
    prefix = _formal_prefix(root, p)
    design = _design()
    policy = FormalPolicy()
    claim = _claim(prefix, _evidence(root), proposition=TEXT, scope=Interval(2, 8))
    reg_path = _write_registration(root / "claims.json", (claim,))
    registration = load_claim_registration(reg_path, prefix, policy)
    from rsi_eda.drs.formal_source import registration_digest

    reg_digest = registration_digest(registration)
    manifest = _manifest(prefix, reg_digest)
    freeze = _freeze(prefix, reg_digest, manifest)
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
    runtime = FakeRuntime(outcomes=outcomes, g2=g2s, new_via=new_via)
    return _SeededFormal(prefix, registration, design, manifest, freeze, claim,
                         booking, runtime, learn, output, policy)


def test_formal_settlement_refuted_publishes(tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    ledger = FormalLedger(10)
    source = ObjectStore(Path(str(world.prefix.prefix.state["memory"])))
    before = read_pointer(source)
    from rsi_eda.drs.formal_source import registration_digest

    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, ledger, world.output,
        freeze=world.freeze, learn=world.learn,
        validation=_validation(registration_digest(world.registration)),
        published=("evt-1",))
    assert result.refuted == result.valid == 1 and result.receipt is not None
    assert result.receipt.status == "PUBLISHED" and result.pending == ""
    assert result.published is True
    assert result.spent == 4 and result.remaining == 6 and result.held == 0
    private = ObjectStore(world.output / "memory")
    assert read_pointer(private).commit_id == result.receipt.commit_id
    assert read_pointer(source) == before
    row = json.loads(result.index.read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["verdict"]["status"] == "REFUTED"
    assert row["receipt"]["status"] == "PUBLISHED"
    assert row["learn"]["published"] is True
    assert row["learn"]["replay"]["ok"] is True
    assert ledger.published == {"p1": result.receipt.commit_id}
    anchor = close_formal(world.output, world.prefix)
    restored_ledger = restore_ledger(world.output / "anchor.json", world.prefix)
    assert restored_ledger.published == ledger.published
    assert restored_ledger.spent == 4 and restored_ledger.remaining == 6
    barrier_output = tmp_path / "next"
    barrier = run_formal_drs(
        world.prefix, world.registration, world.design,
        _booking(world.prefix, barrier_output, world.manifest),
        world.manifest, world.policy, world.runtime, ledger, barrier_output,
        freeze=world.freeze)
    assert barrier.stalled == 1 and "prior publication" in barrier.reasons[0]
    calls = len(world.runtime.calls)
    restored_barrier = run_formal_drs(
        world.prefix, world.registration, world.design,
        _booking(world.prefix, tmp_path / "next2", world.manifest),
        world.manifest, world.policy, world.runtime, restored_ledger,
        tmp_path / "next2", freeze=world.freeze)
    assert restored_barrier.stalled == 1
    assert len(world.runtime.calls) == calls


def test_formal_supported_does_not_publish_or_widen_scope(tmp_path: Path) -> None:
    world = _seeded_formal(tmp_path, outcomes=("violation", "clean"),
                           g2s=("ADVANCE", "ADVANCE"))
    ledger = FormalLedger(10)
    source = ObjectStore(Path(str(world.prefix.prefix.state["memory"])))
    before = read_pointer(source)
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            world.booking, world.manifest, world.policy,
                            world.runtime, ledger, world.output, freeze=world.freeze,
                            learn=world.learn)
    assert result.supported == result.valid == 1 and result.receipt is None
    assert result.pending == "" and result.spent == 4 and result.remaining == 6
    assert result.published is False and not result.held
    assert not (world.output / "memory").exists()
    assert read_pointer(source) == before
    row = json.loads(result.index.read_bytes())
    assert row["published"] is False and row["learn"] is None


def test_formal_refuted_requires_validation_and_new_via(tmp_path: Path) -> None:
    root = tmp_path / "noval"
    world = _seeded_formal(root, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    ledger = FormalLedger(10)
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            world.booking, world.manifest, world.policy,
                            world.runtime, ledger, world.output, freeze=world.freeze,
                            learn=world.learn)
    assert result.refuted == 1 and result.receipt is None and not result.published
    assert result.pending == "independent validation failed or missing"
    assert not (world.output / "memory").exists()
    root2 = tmp_path / "novia"
    world2 = _seeded_formal(root2, outcomes=("violation", "violation"),
                            g2s=("ADVANCE", "REJECTED"), new_via=False)
    from rsi_eda.drs.formal_source import registration_digest

    ledger2 = FormalLedger(10)
    result2 = run_formal_drs(
        world2.prefix, world2.registration, world2.design, world2.booking,
        world2.manifest, world2.policy, world2.runtime, ledger2, world2.output,
        freeze=world2.freeze, learn=world2.learn,
        validation=_validation(registration_digest(world2.registration)),
        published=("evt-1",))
    assert result2.refuted == 1 and result2.receipt is None
    assert not result2.published
    assert "publication not released" in result2.pending or "rejected" in result2.pending


def test_formal_settlement_replay_failure_fails_closed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _seeded_formal(tmp_path, outcomes=("violation", "violation"),
                           g2s=("ADVANCE", "REJECTED"))
    from rsi_eda.drs.formal_source import registration_digest

    def bad_replay(store: Any, event_id: str, context: Any) -> ReplayReport:
        return ReplayReport(False, event_id, "probe mismatch", ("probe",))

    monkeypatch.setattr("rsi_eda.drs.formal_settlement.replay_settlement", bad_replay)
    ledger = FormalLedger(10)
    result = run_formal_drs(
        world.prefix, world.registration, world.design, world.booking,
        world.manifest, world.policy, world.runtime, ledger, world.output,
        freeze=world.freeze, learn=world.learn,
        validation=_validation(registration_digest(world.registration)),
        published=("evt-1",))
    assert result.receipt is None and result.published is False
    assert "replay" in result.pending and "probe mismatch" in result.pending
    row = json.loads(result.index.read_bytes())
    assert row["published"] is False
    assert row["learn"]["published"] is False
    assert row["learn"]["replay"]["ok"] is False
    assert not ledger.published


def test_formal_crash_interrupt_preserves_ledger_and_no_rerun(
        tmp_path: Path, base_p: Prefix) -> None:
    root = tmp_path / "case"
    world = _world(root, base_p)
    runtime = FakeRuntime(interrupt="T")
    ledger = FormalLedger(7)
    output = root / "run"
    booking = _booking(world.prefix, output, world.manifest)
    with pytest.raises(KeyboardInterrupt):
        run_formal_drs(world.prefix, world.registration, world.design, booking,
                       world.manifest, FormalPolicy(), runtime, ledger, output,
                       freeze=world.freeze)
    row = json.loads((output / "index.json").read_bytes())
    assert row["formal"] is True and row["controlled"] is False
    assert row["verdict"]["status"] == "INVALID"
    assert row["counts"]["invalid"] == 1
    assert row["ledger"]["spent"] == 4 and row["ledger"]["held"] == 0
    assert row["ledger"]["remaining"] == 3
    assert ledger.spent == 4 and ledger.remaining == 3 and ledger.held == 0
    calls = len(runtime.calls)
    anchor = close_formal(output, world.prefix)
    restored = restore_formal(output / "anchor.json", world.prefix)
    assert restored.status == "INVALID"
    assert restored.spent == 4 and restored.remaining == 3 and restored.held == 0
    assert restored.formal is True and restored.controlled is False
    assert anchor.index_sha == restored.index_sha
    replay = replay_formal(output / "anchor.json", world.prefix)
    assert replay.ok is True and len(runtime.calls) == calls
    with pytest.raises(ValueError, match="no rerun"):
        run_formal_drs(world.prefix, world.registration, world.design, booking,
                       world.manifest, FormalPolicy(), runtime, ledger, output,
                       freeze=world.freeze)
    second = root / "second"
    booking2 = _booking(world.prefix, second, world.manifest)
    stalled = run_formal_drs(world.prefix, world.registration, world.design,
                             booking2, world.manifest, FormalPolicy(), runtime,
                             ledger, second, freeze=world.freeze)
    assert stalled.stalled == 1 and stalled.planned == 1
    assert stalled.spent == 4 and stalled.remaining == 3
    assert any("duplicate pair" in reason for reason in stalled.reasons)
    assert len(runtime.calls) == calls


def test_formal_rescore_and_settlement_interrupts_seal_first(
        tmp_path: Path, base_p: Prefix, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world(tmp_path, base_p)
    runtime = FakeRuntime()
    ledger = FormalLedger(6)
    output = tmp_path / "rescore-error"
    result = run_formal_drs(
        world.prefix, world.registration, world.design,
        _booking(world.prefix, output, world.manifest), world.manifest,
        FormalPolicy(), runtime, ledger, output, freeze=world.freeze,
        rescore=lambda rows: (_ for _ in ()).throw(RuntimeError("score down")))
    assert result.supported == 1 and result.check is not None
    assert not result.check.passed and "error" in result.check.rescore
    assert result.index.is_file()

    root2 = tmp_path / "rescore-interrupt"
    world2 = _world(root2, base_p)
    output2 = root2 / "run"
    with pytest.raises(KeyboardInterrupt):
        run_formal_drs(
            world2.prefix, world2.registration, world2.design,
            _booking(world2.prefix, output2, world2.manifest), world2.manifest,
            FormalPolicy(), FakeRuntime(), FormalLedger(6), output2,
            freeze=world2.freeze,
            rescore=lambda rows: (_ for _ in ()).throw(KeyboardInterrupt("stop")))
    row = json.loads((output2 / "index.json").read_bytes())
    assert row["formal"] is True and "interrupted" in row["pending"]

    root3 = tmp_path / "settle-interrupt"
    world3 = _seeded_formal(root3, outcomes=("violation", "violation"),
                            g2s=("ADVANCE", "REJECTED"))
    from rsi_eda.drs.formal_source import registration_digest

    def interrupt_settle(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("settle stop")

    monkeypatch.setattr("rsi_eda.drs.formal_run.settle_formal", interrupt_settle)
    output3 = root3 / "run"
    with pytest.raises(KeyboardInterrupt):
        run_formal_drs(
            world3.prefix, world3.registration, world3.design, world3.booking,
            world3.manifest, world3.policy, world3.runtime, FormalLedger(10),
            world3.output, freeze=world3.freeze, learn=world3.learn,
            validation=_validation(registration_digest(world3.registration)),
            published=("evt-1",))
    row3 = json.loads((output3 / "index.json").read_bytes())
    assert row3["formal"] is True and "interrupted" in row3["pending"]


def test_formal_manifest_gate_fail_closed_and_authorized_runtime(
        tmp_path: Path, base_p: Prefix) -> None:
    world = _world(tmp_path / "case", base_p)
    inner = FakeRuntime()
    spec_c, spec_t = derive_formal_sides(
        world.claim, world.design,
        _booking(world.prefix, tmp_path / "sides", world.manifest))
    assert spec_c.base_digest == spec_t.base_digest
    assert spec_c.side == "C" and spec_t.side == "T"
    assert spec_c.start_digest != spec_t.start_digest
    assert spec_c.initial_state == "violation" and spec_t.expected == "clean"
    gate = AuthorizedRuntime(None, inner)
    with pytest.raises(PermissionError):
        gate.install_before(spec_c)
    assert inner.calls == []
    partial = freeze_manifest(AUTH, ("install_before",),
                              world.prefix.prefix.digest, world.prefix.index_sha,
                              world.freeze.registration_sha256)
    gate2 = AuthorizedRuntime(partial, inner)
    assert gate2.install_before(spec_c) == "identity"
    initial = FormalStageResult("C", "initial", "ADMITTED", "r", "g")
    with pytest.raises(PermissionError):
        gate2.final_drc(spec_c, initial, "translate_x")
    assert [call[0] for call in inner.calls] == ["install_before"]
    assert require_manifest(partial, "install_before") == partial
    with pytest.raises(PermissionError):
        require_manifest(None, "route")
    tampered = FormalManifest(partial.authorization, partial.tools,
                              partial.prefix_digest, partial.index_sha,
                              partial.registration_sha256, "0" * 64)
    with pytest.raises(ValueError):
        AuthorizedRuntime(tampered, inner).install_before(spec_c)
    assert [call[0] for call in inner.calls] == ["install_before"]


def test_formal_close_restore_replay_and_tamper(tmp_path: Path,
                                                base_p: Prefix) -> None:
    root = tmp_path / "case"
    world = _world(root, base_p)
    runtime = FakeRuntime()
    ledger = FormalLedger(5)
    output = root / "run"
    result = run_formal_drs(world.prefix, world.registration, world.design,
                            _booking(world.prefix, output, world.manifest),
                            world.manifest, FormalPolicy(), runtime, ledger,
                            output, freeze=world.freeze)
    assert result.supported == 1
    calls = len(runtime.calls)
    anchor = close_formal(output, world.prefix)
    assert anchor.formal is True and anchor.controlled is False
    assert anchor.manifest == world.manifest.digest
    restored = restore_formal(output / "anchor.json", world.prefix)
    assert restored.status == "SUPPORTED" and restored.counts["supported"] == 1
    assert restored.spent == 4 and restored.remaining == 1 and restored.held == 0
    assert restored.published is False
    replay = replay_formal(output / "anchor.json", world.prefix)
    assert replay.ok is True and len(runtime.calls) == calls
    wrong_prefix = _formal_prefix(tmp_path / "other", base_p)
    with pytest.raises(ValueError):
        restore_formal(output / "anchor.json", wrong_prefix)
    artifact = output / "ledger.json"
    original = artifact.read_bytes()
    artifact.write_bytes(original + b" ")
    assert replay_formal(output / "anchor.json", world.prefix).ok is False
    with pytest.raises(ValueError):
        restore_formal(output / "anchor.json", world.prefix)
    artifact.write_bytes(original)
    assert replay_formal(output / "anchor.json", world.prefix).ok is True
    index_path = output / "index.json"
    original_index = index_path.read_bytes()
    node = json.loads(original_index)
    node["counts"]["supported"] = "1"
    index_path.write_bytes(json.dumps(node, sort_keys=True).encode())
    assert replay_formal(output / "anchor.json", world.prefix).ok is False
    with pytest.raises(ValueError):
        restore_formal(output / "anchor.json", world.prefix)
    node = json.loads(original_index)
    node["verdict"]["status"] = "REFUTED"
    index_path.write_bytes(json.dumps(node, sort_keys=True).encode())
    assert replay_formal(output / "anchor.json", world.prefix).ok is False
    index_path.write_bytes(original_index)
    anchor_path = output / "anchor.json"
    original_anchor = anchor_path.read_bytes()
    anchor_node = json.loads(original_anchor)
    anchor_node["manifest"] = "f" * 64
    anchor_path.write_bytes(json.dumps(anchor_node, sort_keys=True).encode())
    with pytest.raises(ValueError):
        restore_formal(anchor_path, world.prefix)
    anchor_path.write_bytes(original_anchor)
    assert replay_formal(anchor_path, world.prefix).ok is True
    selection = select_formal_claim(world.prefix, world.registration, FormalPolicy(),
                                    world.design)
    assert selection.status == "SELECTED"
    assert select_formal_claim(world.prefix, world.registration, FormalPolicy(),
                               replace(world.design,
                                       expected=("clean", "clean"))).status == "STALLED"
