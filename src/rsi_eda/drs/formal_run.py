"""Formal P99 run, sealing, close, restore and replay.

This parallel driver never starts a real tool.  Every boundary arrives through
an injected ``FormalRuntime``; the run entry re-verifies the frozen P prefix,
registration digest, external permits/authorization and the frozen manifest
tool allowlist before any charge or runtime call.  A missing claim, manifest,
runtime, tool or booking becomes an honest STALLED/INVALID row with the ledger
preserved; nothing is rerun after a failure or crash.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast

from rsi_eda.drs.formal_booking import FormalLedger, book_pair
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    FormalClaim,
    FormalDesign,
    FormalFreeze,
    FormalManifest,
    FormalPolicy,
    FormalRunResult,
    FormalStatus,
    FormalVerdict,
    PairBooking,
    is_digest,
)
from rsi_eda.drs.formal_runtime import (
    BOUNDARIES,
    AuthorizedRuntime,
    FormalRuntime,
    FormalSideSpec,
    FormalStageResult,
    derive_formal_sides,
)
from rsi_eda.drs.formal_settlement import FormalLearn, settle_formal
from rsi_eda.drs.formal_source import (
    FormalPrefix,
    claim_digest,
    load_formal_prefix,
    registration_digest,
    select_formal_claim,
    verify_claim_evidence,
)
from rsi_eda.drs.formal_validation import (
    FormalP09Anchor,
    FormalP09Plan,
    FormalRetrievalQuery,
    IndependentCase,
    IndependentCheck,
    IndependentRow,
    MemoryFormalRetrieval,
    RescoreResult,
    check_formal_independent,
    check_independent,
    formal_p09_anchor,
    formal_p09_problem,
    formal_plan_digest_parts,
    formal_plan_record,
)
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest

SIDES: tuple[Literal["C", "T"], ...] = ("C", "T")
_COUNT_KEYS = ("planned", "valid", "supported", "refuted", "inconclusive",
               "confounded", "invalid", "stalled")
SUPPORTED_POLICY = "no_widen_no_append"


def _plain(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def _encode(value: object) -> bytes:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def _artifacts(output: Path) -> dict[str, str]:
    table: dict[str, str] = {}
    index = output / "index.json"
    anchor = output / "anchor.json"
    for path in sorted(output.rglob("*")):
        if path.is_dir() or path == index or path == anchor:
            continue
        if path.is_symlink():
            raise ValueError("unexpected formal artifact link")
        table[path.relative_to(output).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return table


def _action_digest(action: str) -> str:
    return sha256(action.encode()).hexdigest()


def _stage_default(side: Literal["C", "T"], stage: Literal["initial", "final"],
                   reason: str) -> FormalStageResult:
    return FormalStageResult(side, stage, "UNVERIFIED", "", "", reason=reason)


def judge_formal_pair(claim: FormalClaim, design: FormalDesign,
                      initials: dict[str, FormalStageResult],
                      finals: dict[str, FormalStageResult],
                      g2: dict[str, str], prepared: dict[str, bool],
                      faults: tuple[str, ...],
                      admitted: bool) -> FormalVerdict:
    """Pair-level verdict from both G1 initial reports, both final DRC and both G2.

    Missing G1 or final reports, definition/action binding failures and any G2
    other than ADVANCE/REJECTED are INVALID (section 3.4/P06).  Confounding is
    the only experimental INCONCLUSIVE class kept separate from invalid runs.
    """
    invalid: list[str] = list(faults)
    inconclusive: list[str] = []

    def report_of(side: Literal["C", "T"], stage: Literal["initial", "final"]) -> str:
        item = initials.get(side) if stage == "initial" else finals.get(side)
        return "" if item is None else item.report_digest

    reports = (report_of("C", "initial"), report_of("T", "initial"),
               report_of("C", "final"), report_of("T", "final"))
    for index, side in enumerate(SIDES):
        start = initials.get(side)
        if start is None:
            invalid.append(f"{side}:missing_initial_report")
            continue
        if start.side != side or start.stage != "initial":
            invalid.append(f"{side}:initial_binding")
        if not prepared.get(side, False):
            invalid.append(f"{side}:prepare_failed")
        if start.status != "ADMITTED":
            detail = f":{start.reason}" if start.reason else ""
            invalid.append(f"{side}:g1:{start.status}{detail}")
        if not start.report_digest:
            invalid.append(f"{side}:initial_report")
        if not start.gds_sha256:
            invalid.append(f"{side}:initial_gds")
        if (start.rule_bundle != design.rule_bundle or start.unit != design.unit
                or start.measure != design.measure):
            invalid.append(f"{side}:initial_definition")
        if start.outcome != design.initial[index]:
            invalid.append(f"{side}:initial_state")
        if start.confounded:
            inconclusive.append(f"{side}:confounded")
    g2_tuple = (g2.get("C", ""), g2.get("T", ""))
    if not admitted or any(side not in finals for side in SIDES):
        if not invalid:
            invalid.append("initial admission not accepted")
        reasons = tuple(dict.fromkeys([*invalid, *inconclusive]))
        return FormalVerdict("INVALID", reasons, g2_tuple, reports)
    expected_action = _action_digest(design.action)
    for index, side in enumerate(SIDES):
        final = finals[side]
        if final.side != side or final.stage != "final":
            invalid.append(f"{side}:final_binding")
        if not final.report_digest:
            invalid.append(f"{side}:final_report")
        elif final.reason:
            invalid.append(f"{side}:final_report:{final.reason}")
        if not final.gds_sha256:
            invalid.append(f"{side}:final_gds")
        if final.hard_status != "PASSED":
            invalid.append(f"{side}:hard_checks")
        if final.action_digest != expected_action:
            invalid.append(f"{side}:action_binding")
        if (final.rule_bundle != design.rule_bundle or final.unit != design.unit
                or final.measure != design.measure):
            invalid.append(f"{side}:final_definition")
        if final.confounded:
            inconclusive.append(f"{side}:confounded")
        if g2_tuple[index] not in ("ADVANCE", "REJECTED"):
            invalid.append(f"{side}:g2:{g2_tuple[index] or 'missing'}")
        if final.outcome not in ("clean", "violation"):
            inconclusive.append(f"{side}:outcome:{final.outcome or 'missing'}")
    if invalid:
        reasons = tuple(dict.fromkeys([*invalid, *inconclusive]))
        return FormalVerdict("INVALID", reasons, g2_tuple, reports)
    if inconclusive:
        return FormalVerdict("INCONCLUSIVE", tuple(dict.fromkeys(inconclusive)),
                             g2_tuple, reports)
    observed = (finals["C"].outcome, finals["T"].outcome)
    if observed == claim.expected:
        return FormalVerdict("SUPPORTED", (), g2_tuple, reports)
    return FormalVerdict(
        "REFUTED",
        (f"proposition refuted: expected {claim.expected[0]}/{claim.expected[1]}, "
         f"observed {observed[0]}/{observed[1]}",),
        g2_tuple, reports)


def _failed_p09_check(plan: FormalP09Plan, reason: str,
                      registration_digest: str, frozen_digest: str,
                      published: tuple[str, ...]) -> IndependentCheck:
    rows: list[IndependentRow] = []
    if isinstance(plan.cases, tuple):
        for case in plan.cases:
            name = getattr(case, "name", "")
            keep = getattr(case, "retain", False)
            rows.append(IndependentRow(
                name if isinstance(name, str) else "",
                keep if type(keep) is bool else False, False, False, reason))
    return IndependentCheck(tuple(rows), False, registration_digest,
                            frozen_digest, len(published), "not_applicable")


def _resolved_publication_plan(plan: FormalP09Plan, output: Path) -> FormalP09Plan:
    if type(plan.retrieval) is not MemoryFormalRetrieval:
        raise ValueError(
            "post-publish validation requires exact MemoryFormalRetrieval")
    root = output / "memory"
    memory_root = root.resolve()
    if plan.query.new.store_root.resolve() != memory_root:
        raise ValueError(
            "formal P09 new snapshot store must be the output memory")
    pointer = read_pointer(ObjectStore(memory_root))
    new_pin = replace(plan.query.new, store_root=memory_root,
                      commit_id=pointer.commit_id,
                      snapshot_id=pointer.snapshot_id,
                      snapshot_sha256=pointer.sha256)
    return replace(plan, query=FormalRetrievalQuery(plan.query.old, new_pin),
                   post_publish=False)


def run_formal_drs(
    prefix: FormalPrefix,
    registration: ClaimRegistration | None,
    design: FormalDesign,
    booking: PairBooking,
    manifest: FormalManifest | None,
    policy: FormalPolicy,
    runtime: FormalRuntime | None,
    ledger: FormalLedger,
    output: Path,
    *,
    freeze: FormalFreeze,
    learn: FormalLearn | None = None,
    validation: tuple[IndependentCase, ...] = (),
    published: tuple[str, ...] = (),
    touched: tuple[str, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str | RescoreResult]
    | None = None,
    append_supported: bool = False,
    p09: FormalP09Plan | None = None,
) -> FormalRunResult:
    """Run one registered formal pair; STALLED/INVALID rows preserve the ledger."""
    policy.validate()
    design.validate()
    booking.validate()
    freeze.validate()
    if append_supported:
        raise ValueError(
            "SUPPORTED evidence append is disabled; conservative no-append "
            "requires an S0 decision")
    if p09 is not None and not isinstance(p09, FormalP09Plan):
        raise ValueError("invalid formal P09 plan")
    if p09 is not None and validation:
        raise ValueError("choose either formal P09 plan or static validation cases")
    output = Path(output)
    if (not output.is_absolute() or output != output.resolve()
            or str(output) != booking.output):
        raise ValueError("formal output must match the absolute booking directory")
    state = prefix.prefix.state
    memory = Path(str(state["memory"])).resolve()
    if output.is_relative_to(memory):
        raise ValueError("output overlaps input memory")
    if output.is_relative_to(prefix.ref.parent.resolve()):
        raise ValueError("output overlaps input prefix")
    evidence_paths = state.get("evidence")
    if isinstance(evidence_paths, dict):
        for name in evidence_paths:
            path = Path(str(name)).resolve()
            if output == path or output.is_relative_to(path.parent):
                raise ValueError("output overlaps input evidence")
    if output.exists() or output.is_symlink():
        raise ValueError("formal output already exists; no rerun")
    loaded = load_formal_prefix(prefix.ref, freeze.prefix_digest, freeze.index_sha)
    if loaded != prefix:
        raise ValueError("formal prefix differs from freeze")
    if (str(state["commit"]) != freeze.commit
            or str(state["snapshot"]["sha256"]) != freeze.snapshot):
        raise ValueError("prefix state differs from freeze")
    reg = registration if registration is not None else ClaimRegistration(1, ())
    reg.validate()
    reg_digest = registration_digest(reg)
    if reg_digest != freeze.registration_sha256:
        raise ValueError("registration differs from freeze")
    for item in reg.claims:
        if item.prefix != prefix.binding():
            raise ValueError("claim prefix binding mismatch")
        if item.authorization != freeze.authorization:
            raise ValueError("claim authorization differs from freeze")
        if any(permit not in freeze.permits for permit in item.permits):
            raise ValueError("claim permit not approved")
    selection = select_formal_claim(prefix, reg, policy, design,
                                    permits=freeze.permits,
                                    authorization=freeze.authorization)
    static: dict[str, object] = dict(
        format=1, scope="formal-p99", formal=True, controlled=False,
        prefix=prefix.prefix.digest, index_sha=prefix.index_sha,
        commit=str(state["commit"]), snapshot=str(state["snapshot"]["sha256"]),
        design=design, booking=booking, manifest=manifest, policy=policy,
        freeze=freeze, registration_digest=reg_digest, selection=selection)
    p09_anchor: FormalP09Anchor | None = None
    p09_info: dict[str, object] | None = None

    def finish(status: FormalStatus, *, planned: int, valid: int = 0,
               supported: int = 0, refuted: int = 0, inconclusive: int = 0,
               confounded: int = 0, invalid: int = 0, stalled: int = 0,
               reasons: tuple[str, ...] = (), missing: tuple[str, ...] = (),
               hits: tuple[str, ...] = (), excluded: tuple[str, ...] = (),
               pending: str = "", published: bool = False,
               claim: FormalClaim | None = None,
               verdict: FormalVerdict | None = None,
               stages: dict[str, tuple[FormalStageResult, FormalStageResult]] | None = None,
               check: IndependentCheck | None = None,
               receipt: Settlement | None = None,
               learn_info: dict[str, object] | None = None) -> FormalRunResult:
        verdict = verdict or FormalVerdict(status, reasons)
        supported_policy = SUPPORTED_POLICY if status == "SUPPORTED" else ""
        if not output.exists():
            output.mkdir(mode=0o700)
        with (output / "ledger.json").open("xb") as stream:
            stream.write(_encode(ledger.snapshot()))
        if stages is not None:
            with (output / "stages.json").open("xb") as stream:
                stream.write(_encode({side: dict(initial=stages[side][0],
                                                final=stages[side][1])
                                      for side in SIDES}))
        record: dict[str, object] = dict(
            static, claim_id=claim.claim_id if claim is not None else "",
            claim_digest=claim_digest(claim) if claim is not None else "",
            ledger=ledger.snapshot(), verdict=verdict,
            counts=dict(planned=planned, valid=valid, supported=supported,
                        refuted=refuted, inconclusive=inconclusive,
                        confounded=confounded, invalid=invalid, stalled=stalled),
            spent=ledger.spent, remaining=ledger.remaining, held=ledger.held,
            reasons=reasons, missing=missing, hits=hits, excluded=excluded,
            pending=pending, published=published, check=check,
            supported_policy=supported_policy, p09=p09_info, learn=learn_info,
            stages=None if stages is None else {
                side: dict(initial=stages[side][0], final=stages[side][1])
                for side in SIDES},
            receipt=None if receipt is None else dict(
                event_id=receipt.event_id, status=receipt.status,
                commit_id=receipt.commit_id, snapshot_id=receipt.snapshot_id,
                candidate_digest=receipt.candidate_digest,
                base_commit=receipt.base_commit),
            artifacts=_artifacts(output))
        with (output / "index.json").open("xb") as stream:
            stream.write(_encode(record))
        return FormalRunResult(
            index=output / "index.json", planned=planned, valid=valid,
            supported=supported, refuted=refuted, inconclusive=inconclusive,
            confounded=confounded, invalid=invalid, stalled=stalled,
            spent=ledger.spent, remaining=ledger.remaining, held=ledger.held,
            receipt=receipt, check=check, reasons=reasons, missing=missing,
            hits=hits, excluded=excluded, pending=pending, published=published,
            usage=ledger.resources(), supported_policy=supported_policy,
            p09_plan_digest=(
                check.plan_digest if p09_info is not None and check is not None
                else ""))

    if design.pair_id != booking.pair_id:
        reason = "design pair mismatch"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), verdict=FormalVerdict("STALLED", (reason,)))
    if selection.status == "STALLED" or selection.claim is None:
        return finish("STALLED", planned=0, stalled=1, reasons=selection.missing,
                      missing=selection.missing,
                      verdict=FormalVerdict("STALLED", selection.missing))
    claim = selection.claim
    if claim.claim_id != booking.claim_id:
        reason = "booking claim mismatch"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    if p09 is not None:
        snapshot_state = state.get("snapshot")
        if not isinstance(snapshot_state, dict):
            raise ValueError("formal P09 prefix snapshot malformed")
        snapshot_id = snapshot_state.get("snapshot_id")
        snapshot_sha = snapshot_state.get("sha256")
        if (not isinstance(snapshot_id, str) or not snapshot_id.strip()
                or not isinstance(snapshot_sha, str) or not snapshot_sha.strip()):
            raise ValueError("formal P09 prefix snapshot malformed")
        try:
            p09_anchor = formal_p09_anchor(
                claim, design,
                old_store_root=Path(str(state["memory"])),
                old_commit_id=str(state["commit"]),
                old_snapshot_id=snapshot_id,
                old_snapshot_sha256=snapshot_sha,
                frozen_evidence=freeze.p09_evidence)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"formal P09 anchor: {exc}") from exc
        problem = formal_p09_problem(p09, p09_anchor, claim=claim, design=design)
        if problem:
            raise ValueError(f"formal P09 plan mismatch: {problem}")
        if p09.post_publish and (
                p09.query.new.store_root.resolve()
                != (output / "memory").resolve()):
            raise ValueError(
                "formal P09 plan mismatch: new store must be output memory")
    if manifest is None:
        reason = "missing formal manifest"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    try:
        manifest.verify()
    except ValueError as exc:
        reason = f"invalid formal manifest: {exc}"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    if (manifest.digest != freeze.manifest_digest
            or manifest.prefix_digest != freeze.prefix_digest
            or manifest.index_sha != freeze.index_sha
            or manifest.registration_sha256 != freeze.registration_sha256
            or manifest.authorization != freeze.authorization):
        reason = "manifest differs from freeze"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    missing_tools = tuple(name for name in BOUNDARIES if name not in manifest.tools)
    if missing_tools:
        reason = "manifest tools missing: " + ", ".join(missing_tools)
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    if runtime is None:
        reason = "missing formal runtime adapter"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    booked = book_pair(reg, booking, manifest, policy, ledger, prefix=prefix)
    if booked.status == "STALLED":
        reason = f"booking: {booked.reason}"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    output.mkdir(mode=0o700)
    effective = AuthorizedRuntime(manifest, runtime)
    spec_c, spec_t = derive_formal_sides(claim, design, booking)
    specs: dict[Literal["C", "T"], FormalSideSpec] = {"C": spec_c, "T": spec_t}
    initials: dict[str, FormalStageResult] = {}
    finals: dict[str, FormalStageResult] = {}
    g2: dict[str, str] = {}
    prepared: dict[str, bool] = {}
    faults: list[str] = []
    interrupted: BaseException | None = None
    verdict = FormalVerdict("INVALID", ("execution did not run",))
    try:
        for side in SIDES:
            spec = specs[side]
            try:
                before = effective.install_before(spec)
                route_value = effective.route(spec)
                normalize_value = effective.normalize(spec)
                sanity_value = effective.sanity(spec)
                after = effective.install_after(spec)
                ok = True
                if not isinstance(before, str) or not before.strip():
                    faults.append(f"{side}:install_identity")
                    ok = False
                elif not isinstance(after, str) or before != after:
                    faults.append(f"{side}:install_identity")
                    ok = False
                elif not isinstance(route_value, str) or not route_value.strip():
                    faults.append(f"{side}:route")
                    ok = False
                elif not isinstance(normalize_value, str) or not normalize_value.strip():
                    faults.append(f"{side}:normalize")
                    ok = False
                elif sanity_value != "clean":
                    faults.append(f"{side}:sanity:{sanity_value}")
                    ok = False
                prepared[side] = ok
            except Exception as exc:
                faults.append(f"{side}:prepare:{type(exc).__name__}: {exc}")
                prepared[side] = False
        admitted = all(prepared.get(side, False) for side in SIDES)
        if admitted:
            for side in SIDES:
                ledger.charge(1, side=side, stage="initial", pair_id=booking.pair_id)
                try:
                    initials[side] = effective.initial_drc(specs[side])
                except Exception as exc:
                    initials[side] = _stage_default(
                        side, "initial", f"{type(exc).__name__}: {exc}")
            admitted = all(side in initials and initials[side].status == "ADMITTED"
                           for side in SIDES)
            if admitted:
                for side in SIDES:
                    ledger.charge(1, side=side, stage="final",
                                  pair_id=booking.pair_id)
                    try:
                        finals[side] = effective.final_drc(
                            specs[side], initials[side], design.action)
                    except Exception as exc:
                        finals[side] = _stage_default(
                            side, "final", f"{type(exc).__name__}: {exc}")
                for side in SIDES:
                    try:
                        g2[side] = effective.g2(specs[side], initials[side],
                                                finals[side])
                    except Exception as exc:
                        g2[side] = "UNVERIFIED"
                        faults.append(f"{side}:g2:{type(exc).__name__}: {exc}")
        verdict = judge_formal_pair(claim, design, initials, finals, g2,
                                    prepared, tuple(faults), admitted)
    except Exception as exc:  # preserve charged rows, held reserve and balance
        verdict = FormalVerdict("INVALID",
                                (f"execution invalid: {type(exc).__name__}: {exc}",),
                                (g2.get("C", ""), g2.get("T", "")), ())
    except BaseException as exc:  # interrupt/crash: seal then re-raise after index write
        interrupted = exc
        verdict = FormalVerdict(
            "INVALID", (f"execution interrupted: {type(exc).__name__}: {exc}",),
            (g2.get("C", ""), g2.get("T", "")), ())
    stages: dict[str, tuple[FormalStageResult, FormalStageResult]] = {}
    for side in SIDES:
        stages[side] = (
            initials.get(side, _stage_default(side, "initial", "not_run")),
            finals.get(side, _stage_default(side, "final", "not_run")))
    pending = "interrupted before completion" if interrupted is not None else ""
    evidence_problem = verify_claim_evidence(claim)
    if interrupted is None and evidence_problem:
        verdict = FormalVerdict(
            "INVALID", (*verdict.reasons, f"frozen evidence changed: {evidence_problem}"),
            verdict.g2, verdict.reports)
        pending = f"frozen evidence changed: {evidence_problem}"
    check: IndependentCheck
    checked_plan: FormalP09Plan | None = p09
    receipt: Settlement | None = None
    published_flag = False
    learn_info: dict[str, object] | None = None

    def run_check(plan: FormalP09Plan | None) -> IndependentCheck:
        nonlocal interrupted, pending
        try:
            if plan is not None:
                return check_formal_independent(
                    plan, registration_digest=reg_digest,
                    frozen_digest=freeze.registration_sha256, published=published,
                    touched_families=touched, rescore=rescore,
                    anchor=p09_anchor, claim=claim, design=design)
            return check_independent(
                validation, registration_digest=reg_digest,
                frozen_digest=freeze.registration_sha256, published=published,
                touched_families=touched, rescore=rescore)
        except BaseException as exc:
            if interrupted is None:
                interrupted = exc
            pending = "interrupted before completion"
            return IndependentCheck(
                (), False, reg_digest, freeze.registration_sha256,
                len(published), "interrupted")

    p09_post_record: dict[str, object] | None = None
    if p09 is None or (p09 is not None and not p09.post_publish):
        check = run_check(p09)
        if interrupted is None and verdict.status == "REFUTED":
            if not policy.learn_refuted:
                pending = "formal Learn disabled by policy"
            elif learn is None:
                pending = "no approved Learn input"
            elif not check.passed:
                pending = "independent validation failed or missing"
            else:
                try:
                    settled = settle_formal(
                        prefix, claim, design, booking, booked.identity, verdict,
                        (stages["C"], stages["T"]), learn, output, freeze, manifest,
                        policy=policy)
                    learn_info = dict(
                        published=settled.published, pending=settled.pending,
                        replay=None if settled.replay is None else dict(
                            ok=settled.replay.ok, event_id=settled.replay.event_id,
                            first_mismatch=settled.replay.first_mismatch,
                            checked=list(settled.replay.checked)),
                        receipt=None if settled.receipt is None
                        else settled.receipt.event_id, audit=settled.audit_path)
                    if settled.published and settled.receipt is not None:
                        receipt = settled.receipt
                        published_flag = True
                        if receipt.commit_id:
                            ledger.record_publication(
                                booking.pair_id, receipt.commit_id)
                        pending = ""
                    else:
                        receipt = None
                        pending = settled.pending or "publication not released"
                except Exception as exc:
                    pending = f"settlement blocked: {type(exc).__name__}: {exc}"
                    learn_info = dict(published=False, pending=pending, replay=None)
                except BaseException as exc:
                    if interrupted is None:
                        interrupted = exc
                    pending = "interrupted before completion"
                    learn_info = dict(published=False, pending=pending, replay=None)
    elif interrupted is not None:
        check = IndependentCheck((), False, reg_digest,
                                 freeze.registration_sha256, len(published),
                                 "interrupted")
    elif verdict.status == "REFUTED" and policy.learn_refuted and learn is not None:
        try:
            settled = settle_formal(
                prefix, claim, design, booking, booked.identity, verdict,
                (stages["C"], stages["T"]), learn, output, freeze, manifest,
                policy=policy)
            learn_info = dict(
                published=settled.published, pending=settled.pending,
                replay=None if settled.replay is None else dict(
                    ok=settled.replay.ok, event_id=settled.replay.event_id,
                    first_mismatch=settled.replay.first_mismatch,
                    checked=list(settled.replay.checked)),
                receipt=None if settled.receipt is None
                else settled.receipt.event_id, audit=settled.audit_path)
            if settled.published and settled.receipt is not None:
                receipt = settled.receipt
                published_flag = True
                if receipt.commit_id:
                    ledger.record_publication(booking.pair_id, receipt.commit_id)
                pending = ""
            else:
                receipt = None
                pending = settled.pending or "publication not released"
        except Exception as exc:
            pending = f"settlement blocked: {type(exc).__name__}: {exc}"
            learn_info = dict(published=False, pending=pending, replay=None)
        except BaseException as exc:
            if interrupted is None:
                interrupted = exc
            pending = "interrupted before completion"
            learn_info = dict(published=False, pending=pending, replay=None)
        if interrupted is not None:
            check = IndependentCheck((), False, reg_digest,
                                     freeze.registration_sha256, len(published),
                                     "interrupted")
        elif receipt is not None:
            try:
                resolved = _resolved_publication_plan(p09, output)
            except ValueError as exc:
                check = _failed_p09_check(
                    p09, f"publication snapshot unavailable: {exc}",
                    reg_digest, freeze.registration_sha256, published)
                pending = "independent validation failed or missing"
                checked_plan = None
            else:
                checked_plan = resolved
                check = run_check(resolved)
                if interrupted is None and not check.passed and not pending:
                    pending = "independent validation failed or missing"
                if check.plan_digest:
                    p09_post_record = formal_plan_record(
                        resolved, rescore_audit=check.rescore_audit,
                        post_publish=True)
                    check = replace(
                        check, plan_digest=str(p09_post_record["plan_digest"]))
        else:
            check = _failed_p09_check(
                p09, "post-publish independent validation requires publication",
                reg_digest, freeze.registration_sha256, published)
            checked_plan = None
    elif verdict.status == "REFUTED":
        if not policy.learn_refuted:
            pending = "formal Learn disabled by policy"
        elif learn is None:
            pending = "no approved Learn input"
        check = _failed_p09_check(
            p09, "post-publish independent validation requires publication",
            reg_digest, freeze.registration_sha256, published)
        checked_plan = None
    else:
        check = _failed_p09_check(
            p09, "post-publish independent validation requires publication",
            reg_digest, freeze.registration_sha256, published)
        checked_plan = None
    if p09_post_record is not None:
        p09_info = p09_post_record
    elif (p09 is not None and p09_anchor is not None and interrupted is None
            and checked_plan is not None and check.plan_digest):
        try:
            p09_info = formal_plan_record(
                checked_plan, rescore_audit=check.rescore_audit,
                post_publish=False)
        except Exception:
            p09_info = None
    hits = tuple(row.name for row in check.rows if row.keep and row.hit)
    excluded = tuple(row.name for row in check.rows if not row.keep and row.excluded)
    if interrupted is None:
        ledger.release_unused()
    result = finish(
        verdict.status, planned=1,
        valid=int(verdict.status in ("SUPPORTED", "REFUTED")),
        supported=int(verdict.status == "SUPPORTED"),
        refuted=int(verdict.status == "REFUTED"),
        inconclusive=int(verdict.status == "INCONCLUSIVE"),
        confounded=int(any("confounded" in reason for reason in verdict.reasons)),
        invalid=int(verdict.status == "INVALID"),
        stalled=int(verdict.status == "STALLED"),
        claim=claim, verdict=verdict, stages=stages, check=check, receipt=receipt,
        reasons=verdict.reasons, pending=pending, published=published_flag,
        hits=hits, excluded=excluded, learn_info=learn_info)
    if interrupted is not None:
        raise interrupted
    return result


@dataclass(frozen=True)
class FormalAnchor:
    index: Path
    index_sha: str
    prefix: str
    manifest: str
    commit: str
    snapshot: str
    formal: Literal[True] = True
    controlled: Literal[False] = False


@dataclass(frozen=True)
class FormalRestored:
    index: Path
    index_sha: str
    prefix: str
    manifest: str
    commit: str
    snapshot: str
    status: FormalStatus
    counts: dict[str, int]
    spent: int
    held: int
    remaining: int
    published: bool
    formal: Literal[True] = True
    controlled: Literal[False] = False
    p09_plan_digest: str = ""


@dataclass(frozen=True)
class FormalReplay:
    ok: bool
    checked: tuple[str, ...]
    detail: str = ""


def _manifest_digest(data: dict[str, object]) -> str:
    manifest = data.get("manifest")
    if isinstance(manifest, dict):
        digest = manifest.get("digest")
        if isinstance(digest, str):
            return digest
    return ""


_P09_PIN_KEYS = frozenset({
    "store_root", "commit_id", "snapshot_id", "snapshot_sha256", "mode",
    "view_id", "view_sha256", "retrieval_strategy",
})
_P09_SCOPE_KEYS = frozenset({
    "experience_id", "old_revision", "new_revision", "claim",
    "old_observations", "new_observations", "add",
})
_P09_OBS_KEYS = frozenset({"fact", "operator", "value", "unit"})


def _p09_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(label)
    return value


def _p09_pin_record_problem(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != _P09_PIN_KEYS:
        raise ValueError(f"invalid P09 {label} pin record")
    data = cast(dict[str, object], value)
    for key in ("store_root", "commit_id", "snapshot_id", "mode",
                "retrieval_strategy"):
        text = data[key]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"invalid P09 {label} pin field")
    if not is_digest(data["snapshot_sha256"]):
        raise ValueError(f"invalid P09 {label} snapshot digest")
    root = Path(str(data["store_root"]))
    if not root.is_absolute():
        raise ValueError(f"invalid P09 {label} store root")
    mode = data["mode"]
    if mode not in ("repair", "acceptance", "evaluation"):
        raise ValueError(f"invalid P09 {label} mode")
    view_id, view_sha = data["view_id"], data["view_sha256"]
    if mode == "repair":
        if view_id is not None or view_sha is not None:
            raise ValueError(f"invalid P09 {label} repair view")
    elif (not isinstance(view_id, str) or not view_id.strip()
          or not is_digest(view_sha)):
        raise ValueError(f"invalid P09 {label} view pins")
    return data


def _p09_scope_record_problem(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != _P09_SCOPE_KEYS:
        raise ValueError("invalid P09 scope record")
    data = cast(dict[str, object], value)
    for key in ("experience_id", "claim"):
        text = data[key]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("invalid P09 scope field")
    add = data["add"]
    if type(add) is not bool:
        raise ValueError("invalid P09 scope add flag")
    old_rev, new_rev = data["old_revision"], data["new_revision"]
    if type(old_rev) is not int or type(new_rev) is not int:
        raise ValueError("invalid P09 scope revisions")
    if add:
        if old_rev != 0 or new_rev != 1:
            raise ValueError("invalid add P09 scope revisions")
    elif old_rev < 1 or new_rev != old_rev + 1:
        raise ValueError("invalid P09 scope revisions")
    parsed: list[tuple[dict[str, object], dict[str, object]]] = []
    for index, key in enumerate(("old_observations", "new_observations")):
        group = data[key]
        if not isinstance(group, list) or len(group) != 2:
            raise ValueError("invalid P09 scope observations")
        rows: list[dict[str, object]] = []
        for item in group:
            if not isinstance(item, dict) or set(item) != _P09_OBS_KEYS:
                raise ValueError("invalid P09 scope observation")
            obs = cast(dict[str, object], item)
            fact, unit = obs["fact"], obs["unit"]
            allowed_low = ("gte", "gt") if index == 1 else ("gte",)
            if (not isinstance(fact, str) or not fact.strip()
                    or not isinstance(unit, str) or not unit.strip()
                    or obs["operator"] not in (*allowed_low, "lte")
                    or type(obs["value"]) is not int):
                raise ValueError("invalid P09 scope observation")
            rows.append(obs)
        low, high = rows
        allowed_low = ("gte", "gt") if index == 1 else ("gte",)
        if low["operator"] not in allowed_low or high["operator"] != "lte":
            raise ValueError("invalid P09 scope observation order")
        if (low["fact"], low["unit"]) != (high["fact"], high["unit"]):
            raise ValueError("invalid P09 scope observation bounds")
        low_value = _p09_int(low["value"], "invalid P09 scope observation")
        high_value = _p09_int(high["value"], "invalid P09 scope observation")
        if low_value > high_value:
            raise ValueError("invalid P09 scope observation bounds")
        parsed.append((low, high))
    old_low, old_high = parsed[0]
    new_low, new_high = parsed[1]
    if (new_low["fact"], new_low["unit"]) != (old_low["fact"], old_low["unit"]):
        raise ValueError("P09 scope variable mismatch")
    old_low_value = _p09_int(old_low["value"], "invalid P09 scope observation")
    old_high_value = _p09_int(old_high["value"], "invalid P09 scope observation")
    new_low_value = _p09_int(new_low["value"], "invalid P09 scope observation")
    new_high_value = _p09_int(new_high["value"], "invalid P09 scope observation")
    if new_low_value < old_low_value or new_high_value > old_high_value:
        raise ValueError("P09 scope is not a narrowing")
    return data


def _verify_p09_record(data: dict[str, object], prefix: FormalPrefix) -> tuple[str, ...]:
    check = data.get("check")
    check_plan = ""
    if isinstance(check, dict):
        value = check.get("plan_digest", "")
        if not isinstance(value, str):
            raise ValueError("invalid P09 check digest")
        check_plan = value
    p09 = data.get("p09")
    if p09 is None:
        if check_plan:
            raise ValueError("missing P09 plan record")
        return ()
    if not isinstance(p09, dict) or not isinstance(check, dict):
        raise ValueError("invalid P09 record")
    p09_data = cast(dict[str, object], p09)
    check_data = cast(dict[str, object], check)
    scope = _p09_scope_record_problem(p09_data.get("scope"))
    query = p09_data.get("query")
    if not isinstance(query, dict) or set(query) != {"old", "new"}:
        raise ValueError("invalid P09 query record")
    query_data = cast(dict[str, object], query)
    old_pin = _p09_pin_record_problem(query_data["old"], "old")
    new_pin = _p09_pin_record_problem(query_data["new"], "new")
    state = prefix.prefix.state
    snapshot_state = state.get("snapshot")
    if not isinstance(snapshot_state, dict):
        raise ValueError("invalid P09 prefix snapshot")
    old_root = Path(str(old_pin["store_root"]))
    if (old_root.resolve() != Path(str(state["memory"])).resolve()):
        raise ValueError("P09 old snapshot store mismatch")
    if (old_pin["commit_id"] != str(state["commit"])
            or old_pin["snapshot_id"] != str(snapshot_state.get("snapshot_id", ""))
            or old_pin["snapshot_sha256"] != str(snapshot_state.get("sha256", ""))):
        raise ValueError("P09 old snapshot mismatch")
    post_publish = p09_data.get("post_publish")
    if type(post_publish) is not bool:
        raise ValueError("invalid P09 post_publish flag")
    if post_publish and data.get("published") is True:
        receipt = data.get("receipt")
        booking = data.get("booking")
        if not isinstance(receipt, dict) or not isinstance(booking, dict):
            raise ValueError("invalid P09 publication record")
        output_text = booking.get("output")
        if not isinstance(output_text, str) or not output_text:
            raise ValueError("missing P09 output binding")
        expected_root = (Path(output_text) / "memory").resolve()
        if Path(str(new_pin["store_root"])).resolve() != expected_root:
            raise ValueError("P09 new snapshot store mismatch")
        if (new_pin["commit_id"] != str(receipt.get("commit_id", ""))
                or new_pin["snapshot_id"] != str(receipt.get("snapshot_id", ""))):
            raise ValueError("P09 new snapshot differs from publication")
    scope_digest = canonical_digest(scope)
    query_digest = canonical_digest({"old": old_pin, "new": new_pin})
    for source in (p09_data, check_data):
        if source.get("scope_digest") != scope_digest:
            raise ValueError("P09 scope digest mismatch")
        if source.get("query_digest") != query_digest:
            raise ValueError("P09 query digest mismatch")
    evidence = p09_data.get("evidence")
    if not isinstance(evidence, str) or not is_digest(evidence):
        raise ValueError("invalid P09 evidence digest")
    if (p09_data.get("evidence_digest") != evidence
            or check_data.get("evidence_digest") != evidence):
        raise ValueError("P09 evidence digest mismatch")
    freeze = data.get("freeze")
    if not isinstance(freeze, dict) or freeze.get("p09_evidence") != evidence:
        raise ValueError("P09 evidence differs from freeze")
    cases_digest = p09_data.get("cases_digest")
    permits_digest = p09_data.get("permits_digest")
    if not is_digest(cases_digest) or not is_digest(permits_digest):
        raise ValueError("invalid P09 case or permit digest")
    if (check_data.get("cases_digest") != cases_digest
            or check_data.get("permits_digest") != permits_digest):
        raise ValueError("P09 case or permit digest mismatch")
    rescorer = p09_data.get("rescorer")
    if not isinstance(rescorer, str):
        raise ValueError("invalid P09 rescorer record")
    touched = p09_data.get("touched_identities")
    if (not isinstance(touched, list)
            or any(not isinstance(item, str) or not item.strip()
                   for item in touched)):
        raise ValueError("invalid P09 touched identities")
    plan_digest = formal_plan_digest_parts(
        scope_digest, query_digest, str(cases_digest), evidence,
        tuple(touched), str(permits_digest), rescorer,
        post_publish=post_publish)
    if (p09_data.get("plan_digest") != plan_digest
            or check_data.get("plan_digest") != plan_digest):
        raise ValueError("P09 plan digest mismatch")
    if p09_data.get("rescore_audit") != check_data.get("rescore_audit"):
        raise ValueError("P09 rescore audit mismatch")
    return ("p09",)


def _verify_artifacts(output: Path, table: object) -> None:
    if not isinstance(table, dict) or not table:
        raise ValueError("missing formal artifact table")
    for name, digest in table.items():
        path = output / str(name)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing formal artifact: {name}")
        if sha256(path.read_bytes()).hexdigest() != str(digest):
            raise ValueError(f"changed formal artifact: {name}")


def close_formal(output: Path, prefix: FormalPrefix) -> FormalAnchor:
    """Seal the formal index digest and artifact table into an exclusive anchor."""
    output = Path(output)
    index = output / "index.json"
    if index.is_symlink() or not index.is_file():
        raise ValueError("missing formal index")
    raw = index.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("formal") is not True
            or data.get("controlled") is not False
            or data.get("prefix") != prefix.prefix.digest
            or data.get("index_sha") != prefix.index_sha):
        raise ValueError("formal index is not bound to this P")
    _verify_artifacts(output, data.get("artifacts"))
    index_sha = sha256(raw).hexdigest()
    manifest = _manifest_digest(data)
    commit, snapshot = str(data.get("commit", "")), str(data.get("snapshot", ""))
    anchor = dict(version=1, index=str(index.resolve()), index_sha=index_sha,
                  prefix=prefix.prefix.digest, index_pin=prefix.index_sha,
                  commit=commit, snapshot=snapshot, manifest=manifest,
                  formal=True, controlled=False)
    with (output / "anchor.json").open("xb") as stream:
        stream.write(_encode(anchor))
    return FormalAnchor(index.resolve(), index_sha, prefix.prefix.digest, manifest,
                        commit, snapshot)


def restore_formal(anchor_path: Path, prefix: FormalPrefix) -> FormalRestored:
    """Reconstruct a formal result from sealed files without any runtime call."""
    anchor_path = Path(anchor_path)
    if anchor_path.is_symlink() or not anchor_path.is_file():
        raise ValueError("missing formal anchor")
    anchor = json.loads(anchor_path.read_bytes())
    if (not isinstance(anchor, dict) or anchor.get("formal") is not True
            or anchor.get("controlled") is not False):
        raise ValueError("not a formal anchor")
    index = anchor_path.parent / "index.json"
    if str(index.resolve()) != anchor.get("index"):
        raise ValueError("anchor names another index")
    raw = index.read_bytes()
    if sha256(raw).hexdigest() != anchor.get("index_sha"):
        raise ValueError("formal index differs from anchor")
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("formal") is not True
            or data.get("controlled") is not False
            or data.get("prefix") != prefix.prefix.digest
            or data.get("index_sha") != prefix.index_sha
            or anchor.get("prefix") != prefix.prefix.digest
            or anchor.get("index_pin") != prefix.index_sha):
        raise ValueError("formal index is not bound to this P")
    state = prefix.prefix.state
    if (data.get("commit") != str(state["commit"])
            or data.get("snapshot") != str(state["snapshot"]["sha256"])
            or anchor.get("commit") != data.get("commit")
            or anchor.get("snapshot") != data.get("snapshot")):
        raise ValueError("formal index differs from P state")
    if anchor.get("manifest") != _manifest_digest(data):
        raise ValueError("anchor manifest differs from index")
    _verify_artifacts(index.parent, data.get("artifacts"))
    ledger = data.get("ledger")
    verdict = data.get("verdict")
    counts = data.get("counts")
    if (not isinstance(ledger, dict) or not isinstance(verdict, dict)
            or not isinstance(counts, dict) or not isinstance(verdict.get("status"), str)):
        raise ValueError("incomplete formal index")
    spent, held, limit = ledger.get("spent"), ledger.get("held"), ledger.get("limit")
    if (type(spent) is not int or type(held) is not int or type(limit) is not int
            or spent < 0 or held < 0 or limit < 0 or spent + held > limit
            or ledger.get("remaining") != limit - spent - held):
        raise ValueError("invalid formal ledger")
    if (set(counts) != set(_COUNT_KEYS)
            or any(type(value) is not int or value < 0 for value in counts.values())):
        raise ValueError("invalid formal counts")
    if not isinstance(data.get("published"), bool) or not isinstance(data.get("pending"), str):
        raise ValueError("invalid formal publication state")
    status = str(verdict["status"])
    if status not in ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "INVALID", "STALLED"):
        raise ValueError("unknown formal verdict")
    typed_status = cast(FormalStatus, status)
    clean_counts = {str(k): int(v) for k, v in counts.items()}
    _verify_p09_record(data, prefix)
    check_doc = data.get("check")
    p09_digest = ""
    if isinstance(check_doc, dict) and isinstance(check_doc.get("plan_digest"), str):
        p09_digest = str(check_doc["plan_digest"])
    return FormalRestored(index, str(anchor["index_sha"]), prefix.prefix.digest,
                          _manifest_digest(data), str(data["commit"]),
                          str(data["snapshot"]), typed_status, clean_counts,
                          spent, held, limit - spent - held, bool(data["published"]),
                          p09_plan_digest=p09_digest)


def restore_ledger(anchor_path: Path, prefix: FormalPrefix) -> FormalLedger:
    """Reconstruct the sealed ledger for cross-process continuation checks."""
    restored = restore_formal(anchor_path, prefix)
    data = json.loads(restored.index.read_bytes())
    ledger = data["ledger"]
    if not isinstance(ledger, dict):
        raise ValueError("invalid formal ledger")
    pairs_raw = ledger.get("pairs")
    repeats_raw = ledger.get("repeats")
    published_raw = ledger.get("published")
    charges_raw = ledger.get("charges")
    rows_raw = ledger.get("rows")
    if (not isinstance(pairs_raw, dict) or not isinstance(repeats_raw, dict)
            or not isinstance(published_raw, dict) or not isinstance(charges_raw, list)
            or not isinstance(rows_raw, list)):
        raise ValueError("invalid formal ledger")
    pairs: dict[str, str] = {}
    for key, value in pairs_raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("invalid formal ledger pairs")
        pairs[key] = value
    repeats: dict[str, tuple[int, ...]] = {}
    for key, value in repeats_raw.items():
        if (not isinstance(key, str) or not isinstance(value, list)
                or any(type(item) is not int or item < 1 for item in value)):
            raise ValueError("invalid formal ledger repeats")
        repeats[key] = tuple(int(item) for item in value)
    published: dict[str, str] = {}
    for key, value in published_raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("invalid formal ledger publications")
        published[key] = value
    charges = [dict(item) for item in charges_raw if isinstance(item, dict)]
    rows = [dict(item) for item in rows_raw if isinstance(item, dict)]
    if len(charges) != len(charges_raw) or len(rows) != len(rows_raw):
        raise ValueError("invalid formal ledger rows")
    registration = ledger.get("registration")
    if not isinstance(registration, str):
        raise ValueError("invalid formal ledger registration")
    return FormalLedger(limit=restored.spent + restored.held + restored.remaining,
                        spent=restored.spent, held=restored.held,
                        registration=registration, pairs=pairs, repeats=repeats,
                        published=published, charges=charges, rows=rows)


def replay_formal(anchor_path: Path, prefix: FormalPrefix) -> FormalReplay:
    """Verify the sealed ledger, counts, verdict and digests; no runtime parameter."""
    try:
        restored = restore_formal(anchor_path, prefix)
        index = restored.index
        data = json.loads(index.read_bytes())
        ledger = data["ledger"]
        counts = restored.counts
        limits = dict(supported=int(restored.status == "SUPPORTED"),
                      refuted=int(restored.status == "REFUTED"),
                      inconclusive=int(restored.status == "INCONCLUSIVE"),
                      invalid=int(restored.status == "INVALID"),
                      stalled=int(restored.status == "STALLED"))
        for key, expected in limits.items():
            if counts.get(key) != expected:
                raise ValueError(f"verdict counts differ: {key}")
        if counts.get("valid") != counts.get("supported", 0) + counts.get("refuted", 0):
            raise ValueError("invalid verdict denominator")
        if not isinstance(ledger.get("rows"), list):
            raise ValueError("missing formal ledger rows")
        if not isinstance(ledger.get("charges"), list):
            raise ValueError("missing formal ledger charges")
        resources = ledger.get("resources")
        if (not isinstance(resources, dict)
                or resources.get("drc") != restored.spent):
            raise ValueError("invalid formal resource ledger")
        checked = ("anchor", "index", "artifacts", "ledger", "counts",
                   "verdict", *_verify_p09_record(data, prefix))
    except (ValueError, OSError, LookupError, TypeError, KeyError) as exc:
        return FormalReplay(False, (), f"{type(exc).__name__}: {exc}")
    return FormalReplay(True, checked)
