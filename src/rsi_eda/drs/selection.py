"""Read a pinned Wide recording. All selections here are controlled only."""
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rsi_eda.memory.binding import Binding, bind
from rsi_eda.memory.eligibility import LearningPermit, SealedSource, admit_learning
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import Match, Observation
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.wide.prefix import Prefix, restore_prefix

if TYPE_CHECKING:
    from rsi_eda.drs.protocol import Design


@dataclass(frozen=True)
class Budget:
    drc: int
    owner: str = "paired_drs"


@dataclass(frozen=True)
class Claim:
    name: str
    kind: Literal["wide", "anomaly", "learn", "coverage"]
    source: SealedSource
    proposition: str
    experience: str
    revision: int
    evidence: tuple[str, ...]
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class Branch:
    prefix_digest: str
    candidates: tuple[Claim, ...]
    permits: tuple[LearningPermit, ...]
    handoffs: tuple[Claim, ...] = ()
    history: tuple[str, ...] = ("wide",)


@dataclass(frozen=True)
class Selection:
    prefix_digest: str
    snapshot: str
    commit: str
    claim: Claim | None
    rejected: tuple[tuple[str, str], ...]
    balance: Budget
    status: str
    missing: tuple[str, ...] = ()
    next_wide: tuple[str, ...] = ()
    route: tuple[str, ...] = ("wide", "paired_drs")
    prefix_ref: str = ""

    def restore(self) -> Prefix:
        """Reload the sealed development history for downstream isolation checks."""
        ref = Path(self.prefix_ref)
        if not ref.is_absolute():
            raise ValueError("missing Wide prefix reference")
        prefix = restore_prefix(ref, self.prefix_digest)
        if (prefix.state["commit"] != self.commit
                or prefix.state["snapshot"]["sha256"] != self.snapshot):
            raise ValueError("selection differs from its opening")
        return prefix

    @property
    def controlled(self) -> Literal[True]:
        return True


def opening_problem(opening: Binding, claim: Claim, policy: SettlementPolicy, design: "Design") -> str:
    """Check the same controlled VIA opening for a trial and its remaining candidates."""
    if opening.status != "LOADED" or opening.mode != "repair":
        return "invalid opening binding"
    if not admit_learning(claim.source, "selection", policy.permits).admitted:
        return "opening permission denied"
    original = next((r for r in opening.entries if r.experience_id == claim.experience), None)
    if original is None or original.revision != claim.revision or original.status == "retired":
        return "opening revision absent or stale"
    scope = Match(design.bundle, "spacing", "via", (
        Observation("margin", "gte", design.scope.lo, "dbu"),
        Observation("margin", "lte", design.scope.hi, "dbu"),
    ))
    if (original.guidance.claim != claim.proposition or original.match != scope
            or "translate_x" not in original.guidance.procedure):
        return "opening claim, action or scope mismatch"
    return ""


def select_claim(prefix: Prefix, branch: Branch, budget: Budget, *,
                 policy: SettlementPolicy | None = None, design: "Design | None" = None) -> Selection:
    if (budget.owner != "paired_drs" or type(budget.drc) is not int or budget.drc < 0
            or branch.history not in (("wide",), ("wide", "paired_drs"))):
        raise ValueError("wrong route or budget")
    restored = restore_prefix(prefix.ref, branch.prefix_digest)
    if restored != prefix:
        raise ValueError("unbound Wide recording")
    state = restored.state
    wide = {(name, task["archive"]["digest"])
            for batch in state["batches"] for name, task_id in batch["queues"]["disputes"]
            for task in batch["tasks"] if task["task_id"] == task_id}
    require_opening = (branch.history == ("wide", "paired_drs")
                       or policy is not None or design is not None)
    opening = None
    if branch.candidates and policy is not None and design is not None:
        opening = bind(restored.binding(policy.registry), ObjectStore(Path(state["memory"])), None)
    rejected = []
    backlog = []
    missing: list[str] = []
    chosen = None
    for item in branch.candidates:
        decision = admit_learning(item.source, "selection", branch.permits)
        reason = decision.reason
        if decision.admitted:
            if item.kind == "wide":
                if (item.source.origin != "wide" or item.source.seal_id not in item.evidence
                        or (item.name, item.source.seal_id) not in wide):
                    reason = "outside settled Wide claims"
            elif item.kind == "anomaly":
                if item.source.origin != "repair":
                    reason = "not an approved repair anomaly"
            elif item.kind == "coverage":
                backlog.append(item.name)
                reason = "next Wide"
            elif item.kind != "learn" or item not in branch.handoffs:
                reason = "not a dispute"
            if (not all(s.strip() for s in (item.name, item.source.seal_id, item.proposition,
                                             item.experience, *item.evidence))
                    or not item.evidence or type(item.revision) is not int or item.revision < 1):
                reason = "missing claim, revision or evidence"
            if not reason and require_opening:
                if opening is None or policy is None or design is None:
                    reason = "missing opening policy and scope"
                else:
                    reason = opening_problem(opening, item, policy, design)
                if reason and reason not in missing:
                    missing.append(reason)
            if not reason and item.missing:
                missing.extend(item.missing)
                reason = "missing " + ", ".join(item.missing)
        if reason:
            rejected.append((item.name, reason))
        elif chosen is None:
            chosen = item
    if chosen is None:
        missing.append("eligible claim")
    if budget.drc < 4:
        missing.append(f"drc:{4 - budget.drc}")
        chosen = None
    return Selection(prefix.digest, state["snapshot"]["sha256"], state["commit"],
                     chosen, tuple(rejected), budget, "SELECTED" if chosen else "STALLED",
                     tuple(missing) if not chosen else (), tuple(backlog), prefix_ref=str(prefix.ref.absolute()))
