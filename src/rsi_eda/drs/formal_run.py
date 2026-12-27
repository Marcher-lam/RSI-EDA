"""Formal P99 run, sealing, close, restore and replay.

This parallel driver never starts a real tool.  Every boundary arrives through
an injected ``FormalRuntime`` (see ``formal_runtime``).  A missing claim,
manifest, runtime or booking becomes an honest STALLED/INVALID row with the
ledger preserved; nothing is rerun after a failure or crash.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

from rsi_eda.drs.formal_booking import FormalLedger, book_pair
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    FormalClaim,
    FormalDesign,
    FormalManifest,
    FormalPolicy,
    FormalRunResult,
    FormalStatus,
    FormalVerdict,
    PairBooking,
)
from rsi_eda.drs.formal_runtime import (
    FormalRuntime,
    FormalSideSpec,
    FormalStageResult,
    derive_formal_sides,
)
from rsi_eda.drs.formal_settlement import FormalLearn, settle_formal
from rsi_eda.drs.formal_source import (
    FormalPrefix,
    claim_digest,
    registration_digest,
    select_formal_claim,
    verify_claim_evidence,
)
from rsi_eda.drs.formal_validation import (
    IndependentCase,
    IndependentCheck,
    IndependentRow,
    check_independent,
)
from rsi_eda.memory.commit import Settlement

SIDES: tuple[Literal["C", "T"], Literal["C", "T"]] = ("C", "T")
_DEFAULT_ACTIONS = ("install_before", "install_after", "route", "normalize",
                    "sanity", "initial_drc", "final_drc", "g2")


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
    for path in sorted(output.rglob("*")):
        if path.is_dir() or path.name in ("index.json", "anchor.json"):
            continue
        if path.is_symlink():
            raise ValueError("unexpected formal artifact link")
        table[path.relative_to(output).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return table


def _action_digest(action: str) -> str:
    return sha256(action.encode()).hexdigest()


def _stage(side: Literal["C", "T"], stage: Literal["initial", "final"], status: str,
           reason: str) -> FormalStageResult:
    return FormalStageResult(side, stage, status, "", "", reason=reason)


def judge_formal_pair(claim: FormalClaim, design: FormalDesign,
                      initials: dict[str, FormalStageResult],
                      finals: dict[str, FormalStageResult],
                      g2: dict[str, str], prepared: dict[str, bool],
                      faults: tuple[str, ...],
                      admitted: bool) -> FormalVerdict:
    """Pair-level verdict from both G1 initial reports, both final DRC and both G2."""
    invalid: list[str] = list(faults)
    inconclusive: list[str] = []
    reports: list[str] = []
    for side in SIDES:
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
        if start.report_digest:
            reports.append(start.report_digest)
        if start.confounded:
            inconclusive.append(f"{side}:confounded")
    g2_tuple = (g2.get("C", ""), g2.get("T", ""))
    if not admitted or any(side not in finals for side in SIDES):
        if not invalid:
            invalid.append("initial admission not accepted")
        return FormalVerdict("INVALID", tuple(dict.fromkeys(invalid)), g2_tuple,
                             tuple(reports))
    expected_action = _action_digest(claim.action)
    for index, side in enumerate(SIDES):
        final = finals[side]
        if final.side != side or final.stage != "final":
            invalid.append(f"{side}:final_binding")
        if not final.report_digest:
            invalid.append(f"{side}:final_report")
        elif final.reason:
            invalid.append(f"{side}:final_report:{final.reason}")
        if final.report_digest:
            reports.append(final.report_digest)
        if final.hard_status != "PASSED":
            invalid.append(f"{side}:hard_checks")
        if final.action_digest != expected_action:
            invalid.append(f"{side}:action_binding")
        if final.confounded:
            inconclusive.append(f"{side}:confounded")
        if g2_tuple[index] not in ("ADVANCE", "REJECTED"):
            inconclusive.append(f"{side}:g2:{g2_tuple[index] or 'missing'}")
        if final.outcome not in ("clean", "violation"):
            inconclusive.append(f"{side}:outcome:{final.outcome or 'missing'}")
    if invalid:
        return FormalVerdict("INVALID", tuple(dict.fromkeys(invalid)), g2_tuple,
                             tuple(reports))
    if inconclusive:
        return FormalVerdict("INCONCLUSIVE", tuple(dict.fromkeys(inconclusive)),
                             g2_tuple, tuple(reports))
    observed = (finals["C"].outcome, finals["T"].outcome)
    if observed == claim.expected:
        return FormalVerdict("SUPPORTED", (), g2_tuple, tuple(reports))
    return FormalVerdict(
        "REFUTED",
        (f"proposition refuted: expected {claim.expected[0]}/{claim.expected[1]}, "
         f"observed {observed[0]}/{observed[1]}",),
        g2_tuple, tuple(reports))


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
    learn: FormalLearn | None = None,
    validation: tuple[IndependentCase, ...] = (),
    published: tuple[str, ...] = (),
    touched: tuple[str, ...] = (),
    rescore: Callable[[tuple[IndependentRow, ...]], str] | None = None,
) -> FormalRunResult:
    """Run one registered formal pair; STALLED/INVALID rows preserve the ledger."""
    policy.validate()
    design.validate()
    booking.validate()
    output = Path(output)
    if (not output.is_absolute() or output != output.resolve()
            or str(output) != booking.output):
        raise ValueError("formal output must match the absolute booking directory")
    if output.exists() or output.is_symlink():
        raise ValueError("formal output already exists; no rerun")
    reg = registration if registration is not None else ClaimRegistration(1, ())
    selection = select_formal_claim(prefix, reg, policy, design)
    state = prefix.prefix.state
    static: dict[str, object] = dict(
        format=1, scope="formal-p99", formal=True, controlled=False,
        prefix=prefix.prefix.digest, index_sha=prefix.index_sha,
        commit=str(state["commit"]), snapshot=str(state["snapshot"]["sha256"]),
        design=design, booking=booking, manifest=manifest, policy=policy,
        registration_digest=registration_digest(reg),
        selection=selection)

    def finish(status: FormalStatus, *, planned: int, valid: int = 0,
               supported: int = 0, refuted: int = 0, inconclusive: int = 0,
               confounded: int = 0, invalid: int = 0, stalled: int = 0,
               reasons: tuple[str, ...] = (), missing: tuple[str, ...] = (),
               hits: tuple[str, ...] = (), excluded: tuple[str, ...] = (),
               pending: str = "", claim: FormalClaim | None = None,
               verdict: FormalVerdict | None = None,
               stages: dict[str, tuple[FormalStageResult, FormalStageResult]] | None = None,
               check: IndependentCheck | None = None,
               receipt: Settlement | None = None) -> FormalRunResult:
        verdict = verdict or FormalVerdict(status, reasons)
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
            spent=ledger.spent, remaining=ledger.limit - ledger.spent,
            reasons=reasons, missing=missing, hits=hits, excluded=excluded,
            pending=pending, check=check,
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
            output / "index.json", planned, valid, supported, refuted,
            inconclusive, confounded, invalid, stalled, ledger.spent,
            ledger.limit - ledger.spent, receipt, check, reasons, missing,
            hits, excluded, pending)

    if selection.status == "STALLED" or selection.claim is None:
        output.mkdir(mode=0o700)
        verdict = FormalVerdict("STALLED", selection.missing)
        return finish("STALLED", planned=0, stalled=1, reasons=selection.missing,
                      missing=selection.missing, verdict=verdict)
    claim = selection.claim
    if manifest is None:
        output.mkdir(mode=0o700)
        reason = "manifest: missing formal manifest"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    try:
        manifest.verify()
    except ValueError as exc:
        output.mkdir(mode=0o700)
        reason = f"manifest: {exc}"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    if runtime is None:
        output.mkdir(mode=0o700)
        reason = "missing formal runtime adapter"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    booked = book_pair(reg, booking, manifest, policy, ledger, prefix=prefix)
    if booked.status == "STALLED":
        output.mkdir(mode=0o700)
        reason = f"booking: {booked.reason}"
        return finish("STALLED", planned=1, stalled=1, reasons=(reason,),
                      missing=(reason,), claim=claim,
                      verdict=FormalVerdict("STALLED", (reason,)))
    spec_c, spec_t = derive_formal_sides(claim, design, booking)
    specs = {"C": spec_c, "T": spec_t}
    output.mkdir(mode=0o700)
    initials: dict[str, FormalStageResult] = {}
    finals: dict[str, FormalStageResult] = {}
    g2: dict[str, str] = {}
    prepared: dict[str, bool] = {}
    faults: list[str] = []
    interrupted: BaseException | None = None
    try:
        for side in SIDES:
            spec = specs[side]
            try:
                before = runtime.install_before(spec)
                runtime.route(spec)
                runtime.normalize(spec)
                runtime.sanity(spec)
                after = runtime.install_after(spec)
                if not before or before != after:
                    faults.append(f"{side}:install_identity")
                    prepared[side] = False
                else:
                    prepared[side] = True
            except Exception as exc:
                faults.append(f"{side}:prepare:{type(exc).__name__}: {exc}")
                prepared[side] = False
        for side in SIDES:
            ledger.charge(1)
            spec = specs[side]
            try:
                initials[side] = runtime.initial_drc(spec)
            except Exception as exc:
                initials[side] = _stage(side, "initial", "UNVERIFIED",
                                        f"{type(exc).__name__}: {exc}")
        admitted = all(prepared.get(side, False) and side in initials
                       and initials[side].status == "ADMITTED" for side in SIDES)
        if admitted:
            for side in SIDES:
                ledger.charge(1)
                spec = specs[side]
                try:
                    finals[side] = runtime.final_drc(spec, initials[side], claim.action)
                except Exception as exc:
                    finals[side] = _stage(side, "final", "UNVERIFIED",
                                          f"{type(exc).__name__}: {exc}")
            for side in SIDES:
                spec = specs[side]
                try:
                    g2[side] = runtime.g2(spec, initials[side], finals[side])
                except Exception as exc:
                    g2[side] = "UNVERIFIED"
                    faults.append(f"{side}:g2:{type(exc).__name__}: {exc}")
        verdict = judge_formal_pair(claim, design, initials, finals, g2,
                                    prepared, tuple(faults), admitted)
    except Exception as exc:  # preserve charged rows, held reserve and balance
        verdict = FormalVerdict("INVALID", (f"execution invalid: {type(exc).__name__}: {exc}",),
                                (g2.get("C", ""), g2.get("T", "")), ())
    except BaseException as exc:  # interrupt/crash: seal then re-raise after index write
        interrupted = exc
        verdict = FormalVerdict(
            "INVALID", (f"execution interrupted: {type(exc).__name__}: {exc}",),
            (g2.get("C", ""), g2.get("T", "")), ())
    stages: dict[str, tuple[FormalStageResult, FormalStageResult]] = {}
    for side in SIDES:
        stages[side] = (
            initials.get(side, _stage(side, "initial", "UNVERIFIED", "not_run")),
            finals.get(side, _stage(side, "final", "UNVERIFIED", "not_run")))
    check = check_independent(
        validation, registration_digest=registration_digest(reg),
        frozen_digest=registration_digest(reg), published=published,
        touched_families=touched, rescore=rescore)
    hits = tuple(row.name for row in check.rows if row.keep and row.hit)
    excluded = tuple(row.name for row in check.rows if not row.keep and row.excluded)
    receipt: Settlement | None = None
    pending = "interrupted before completion" if interrupted is not None else ""
    evidence_problem = verify_claim_evidence(claim)
    if interrupted is not None:
        pass
    elif evidence_problem:
        pending = evidence_problem
    elif verdict.status == "REFUTED":
        if not policy.learn_refuted:
            pending = "formal Learn disabled by policy"
        elif learn is None:
            pending = "no approved Learn input"
        else:
            plan_identity = booked.identity
            try:
                settled = settle_formal(prefix, claim, design, booking, plan_identity,
                                        verdict, (stages["C"], stages["T"]), learn,
                                        output)
                receipt = settled.receipt
                pending = settled.pending
            except (ValueError, OSError, LookupError, RuntimeError, TypeError) as exc:
                pending = f"settlement blocked: {exc}"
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
        reasons=verdict.reasons, pending=pending, hits=hits, excluded=excluded)
    if interrupted is not None:
        raise interrupted
    return result


@dataclass(frozen=True)
class FormalAnchor:
    index: Path
    index_sha: str
    prefix: str
    manifest: str
    formal: Literal[True] = True
    controlled: Literal[False] = False


@dataclass(frozen=True)
class FormalRestored:
    index: Path
    index_sha: str
    prefix: str
    manifest: str
    status: FormalStatus
    counts: dict[str, int]
    spent: int
    held: int
    remaining: int
    formal: Literal[True] = True
    controlled: Literal[False] = False


@dataclass(frozen=True)
class FormalReplay:
    ok: bool
    checked: tuple[str, ...]
    detail: str = ""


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
    manifest = str(data.get("manifest") or "")
    anchor = dict(version=1, index=str(index.resolve()), index_sha=index_sha,
                  prefix=prefix.prefix.digest, index_pin=prefix.index_sha,
                  manifest=manifest, formal=True, controlled=False)
    with (output / "anchor.json").open("xb") as stream:
        stream.write(_encode(anchor))
    return FormalAnchor(index.resolve(), index_sha, prefix.prefix.digest, manifest)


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
            or anchor.get("prefix") != prefix.prefix.digest):
        raise ValueError("formal index is not bound to this P")
    _verify_artifacts(index.parent, data.get("artifacts"))
    ledger = data.get("ledger")
    verdict = data.get("verdict")
    counts = data.get("counts")
    if (not isinstance(ledger, dict) or not isinstance(verdict, dict)
            or not isinstance(counts, dict) or not isinstance(verdict.get("status"), str)):
        raise ValueError("incomplete formal index")
    spent, held, limit = ledger.get("spent"), ledger.get("held"), ledger.get("limit")
    if (type(spent) is not int or type(held) is not int or type(limit) is not int
            or spent < 0 or held < 0 or limit < 0 or spent + held > limit):
        raise ValueError("invalid formal ledger")
    status = str(verdict["status"])
    if status not in ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "INVALID", "STALLED"):
        raise ValueError("unknown formal verdict")
    typed_status = cast(FormalStatus, status)
    clean_counts = {str(k): v for k, v in counts.items() if type(v) is int}
    return FormalRestored(index, str(anchor["index_sha"]), prefix.prefix.digest,
                          str(anchor.get("manifest", "")), typed_status, clean_counts,
                          spent, held, limit - spent)


def replay_formal(anchor_path: Path, prefix: FormalPrefix) -> FormalReplay:
    """Verify the sealed ledger, counts and digests; no runtime parameter exists."""
    try:
        restored = restore_formal(anchor_path, prefix)
        index = restored.index
        data = json.loads(index.read_bytes())
        ledger = data["ledger"]
        counts = restored.counts
        if ledger.get("remaining") != ledger.get("limit", 0) - ledger.get("spent", 0):
            raise ValueError("invalid ledger balance")
        if counts.get("valid", 0) != (counts.get("supported", 0)
                                      + counts.get("refuted", 0)):
            raise ValueError("invalid verdict denominator")
        if not isinstance(ledger.get("rows"), list):
            raise ValueError("missing formal ledger rows")
    except (ValueError, OSError, LookupError, TypeError, KeyError) as exc:
        return FormalReplay(False, (), f"{type(exc).__name__}: {exc}")
    return FormalReplay(True, ("anchor", "index", "artifacts", "ledger", "counts"))
