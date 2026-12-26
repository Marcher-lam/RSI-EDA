"""D10: bind one Block candidate's formal evidence for the shared G2 gate."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from rsi_eda.block.assets import AssetSet
from rsi_eda.block.connectivity import Extraction, RouteCheck
from rsi_eda.block.environment import InstallCheck
from rsi_eda.block.materialize import BlockCandidate
from rsi_eda.block.normalize import OfficialReport
from rsi_eda.block.sanity import SanityCheck
from rsi_eda.gates.g2 import Policy, Verdict, judge
from rsi_eda.runtime.binding import (
    ActionRecord,
    CheckStatus,
    MarkerFact,
    Verification,
)
from rsi_eda.runtime.budget import Ledger


@dataclass(frozen=True)
class BlockParent:
    digest: str
    gds_sha256: str
    script_sha256: str | None
    verification_id: str
    report: OfficialReport


@dataclass(frozen=True)
class BlockDrcEvidence:
    verification_id: str
    status: Literal["VERIFIED", "UNVERIFIED"]
    gds_sha256: str
    deck_sha256: str
    report_path: str
    report_sha256: str
    reason: str = ""


@dataclass(frozen=True)
class BlockContext:
    assets: AssetSet
    installs: tuple[InstallCheck, ...]
    drc: BlockDrcEvidence
    official: OfficialReport
    sanity: SanityCheck
    routes: RouteCheck
    policy: Policy
    catalog: tuple[str, ...]
    ledger: Ledger
    extraction: Extraction = Extraction()


@dataclass(frozen=True)
class CostEntry:
    resource: str
    charged: int
    completed: int
    failed: int
    not_started: int


@dataclass(frozen=True)
class BlockVerification:
    status: Literal["VERIFIED", "UNVERIFIED", "INVALID"]
    reason: str
    verification_id: str | None
    parent_digest: str
    candidate_digest: str | None
    verification: Verification
    hard_items: tuple[tuple[str, CheckStatus, tuple[str, ...]], ...]
    costs: tuple[CostEntry, ...]
    verdict: Verdict


def _digest(path: str) -> str | None:
    try:
        return sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _costs(ledger: Ledger) -> tuple[CostEntry, ...]:
    entries: list[CostEntry] = []
    for name in ("drc", "sanity"):
        balance = ledger.balance(name)
        entries.append(
            CostEntry(
                name,
                balance.charged,
                balance.completed,
                balance.failed,
                balance.not_started,
            )
        )
    return tuple(entries)


def verify_block(
    parent: BlockParent, candidate: BlockCandidate, context: BlockContext
) -> BlockVerification:
    assets = context.assets
    drc = context.drc
    official = context.official
    deck_entry = assets.entries.get("deck")
    deck_sha = deck_entry.sha256 if deck_entry is not None else None
    costs = _costs(context.ledger)
    catalog = tuple(context.catalog)
    drc_id = drc.verification_id
    vid: str | None = (
        drc_id if isinstance(drc_id, str) and drc_id.strip() else None
    )
    candidate_facts: tuple[MarkerFact, ...] | None = tuple(
        MarkerFact(rule, key, mult) for rule, key, mult in official.positions
    )
    parent_facts: tuple[MarkerFact, ...] | None = tuple(
        MarkerFact(rule, key, mult) for rule, key, mult in parent.report.positions
    )
    hard_items: list[tuple[str, CheckStatus, tuple[str, ...]]] = []
    action_sha: str | None = None
    if (
        candidate.script_path
        and candidate.script_sha256
        and isinstance(candidate.revision, str)
        and candidate.revision.strip()
    ):
        action_sha = ActionRecord(
            parent_digest=parent.digest,
            revision=candidate.revision,
            inputs=f"{assets.case}:{official.raw_sha256}",
            script_path=candidate.script_path,
            script_sha256=candidate.script_sha256,
            kind="block",
        ).sha256

    def finish(
        status: Literal["VERIFIED", "UNVERIFIED", "INVALID"],
        reason: str,
        hard_status: CheckStatus | None = None,
    ) -> BlockVerification:
        verification = Verification(
            status=status,
            reason=reason,
            parent_digest=parent.digest,
            candidate_digest=candidate.gds_sha256,
            revision=candidate.revision,
            action_sha256=action_sha,
            verification_id=vid,
            report_sha256=official.raw_sha256,
            candidate_path=candidate.gds_path,
            report_path=official.raw_path,
            parent_verification_id=parent.verification_id,
            parent_report_sha256=parent.report.raw_sha256,
            parent_gds_sha256=parent.gds_sha256,
            deck_sha256=deck_sha,
            parent_deck_sha256=deck_sha,
            candidate_facts=candidate_facts,
            parent_facts=parent_facts,
            hard_status=hard_status,
            hard_items=tuple(hard_items) if hard_status is not None else None,
            catalog=catalog,
        )
        verdict = judge(verification, context.policy)
        return BlockVerification(
            status,
            reason,
            vid,
            parent.digest,
            candidate.gds_sha256,
            verification,
            tuple(hard_items),
            costs,
            verdict,
        )

    if candidate.status != "LOCKED":
        return finish("INVALID", f"candidate not locked: {candidate.status}")
    if (
        not candidate.gds_path
        or not candidate.script_path
        or not candidate.gds_sha256
        or not candidate.script_sha256
    ):
        return finish("INVALID", "incomplete candidate binding")
    if candidate.parent_digest != parent.digest:
        return finish("INVALID", "parent mismatch")
    if vid is None:
        return finish("INVALID", "missing verification id")
    if vid == parent.verification_id:
        return finish("INVALID", "verification id reused across reports")
    if parent.report.status != "OK":
        return finish(
            "UNVERIFIED",
            f"parent report unverified: {parent.report.reason or parent.report.status}",
        )
    if _digest(parent.report.raw_path) != parent.report.raw_sha256:
        return finish("INVALID", "parent report changed")
    if parent.report.case != assets.case:
        return finish("INVALID", "parent report case mismatch")
    if _digest(candidate.gds_path) != candidate.gds_sha256:
        return finish("INVALID", "candidate GDS changed")
    if _digest(candidate.script_path) != candidate.script_sha256:
        return finish("INVALID", "candidate script changed")
    if _digest(official.raw_path) != official.raw_sha256:
        return finish("INVALID", "official report changed")
    if deck_entry is None or _digest(str(deck_entry.path)) != deck_sha:
        return finish("INVALID", "deck changed")
    if not context.installs or any(not item.valid for item in context.installs):
        return finish("INVALID", "install check invalid")
    if drc.status != "VERIFIED":
        return finish("UNVERIFIED", f"drc unverified: {drc.reason}")
    if drc.gds_sha256 != candidate.gds_sha256:
        return finish("INVALID", "drc bound to different GDS")
    if drc.deck_sha256 != deck_sha:
        return finish("INVALID", "drc bound to different deck")
    if (
        drc.report_path != official.raw_path
        or drc.report_sha256 != official.raw_sha256
    ):
        return finish("INVALID", "report source mismatch")
    if _digest(drc.report_path) != drc.report_sha256:
        return finish("INVALID", "drc report changed")
    if official.case != assets.case:
        return finish("INVALID", "official report case mismatch")
    if official.status != "OK":
        return finish("UNVERIFIED", f"official normalization failed: {official.reason}")
    if (
        not catalog
        or len(set(catalog)) != len(catalog)
        or any(not isinstance(name, str) or not name.strip() for name in catalog)
    ):
        return finish("INVALID", "invalid rule catalog")
    if not set(official.rules) <= set(catalog) or not set(parent.report.rules) <= set(
        catalog
    ):
        return finish("INVALID", "catalog does not cover rules")
    sanity_inputs = context.sanity.inputs
    if (
        sanity_inputs.get("candidate_gds") != candidate.gds_sha256
        or sanity_inputs.get("candidate_script") != candidate.script_sha256
        or sanity_inputs.get("original_gds") != assets.entries["gds"].sha256
        or sanity_inputs.get("original_script")
        != assets.entries["layout_script"].sha256
    ):
        return finish("INVALID", "sanity input mismatch")
    if context.ledger.balance("drc").charged < 1:
        return finish("UNVERIFIED", "missing drc accounting")
    if context.ledger.balance("sanity").charged < 1:
        return finish("UNVERIFIED", "missing sanity accounting")

    def push(name: str, status: CheckStatus, detail: str = "") -> None:
        hard_items.append((name, status, (detail,) if detail else ()))

    routes = context.routes
    push("objects", "PASSED")
    push("authorization", "PASSED")
    sanity_status: CheckStatus = context.sanity.status
    push("protection", sanity_status, context.sanity.reason)
    if routes.missing_endpoints or routes.lvs == "missing":
        push("reachability", "UNVERIFIED", "missing endpoint or lvs evidence")
    elif routes.status == "UNVERIFIED":
        push("reachability", "UNVERIFIED", routes.reason)
    else:
        push("reachability", "PASSED")
    route_unverified = (
        routes.status == "UNVERIFIED" and not routes.splits and not routes.shorts
    )
    push(
        "partitions",
        "REJECTED"
        if routes.splits
        else ("UNVERIFIED" if route_unverified else "PASSED"),
        routes.reason,
    )
    push(
        "no_shorts",
        "REJECTED"
        if routes.shorts
        else ("UNVERIFIED" if route_unverified else "PASSED"),
        routes.reason,
    )
    statuses = [item[1] for item in hard_items]
    if "UNVERIFIED" in statuses:
        hard_status: CheckStatus = "UNVERIFIED"
    elif "REJECTED" in statuses:
        hard_status = "REJECTED"
    else:
        hard_status = "PASSED"
    return finish("VERIFIED", "", hard_status)
