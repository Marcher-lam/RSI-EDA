"""Read a pinned Wide recording. All selections here are controlled only."""
from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.eligibility import LearningPermit, SealedSource, admit_learning
from rsi_eda.wide.prefix import Prefix, restore_prefix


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

    @property
    def controlled(self) -> Literal[True]:
        return True


def select_claim(prefix: Prefix, branch: Branch, budget: Budget) -> Selection:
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
                     tuple(missing) if not chosen else (), tuple(backlog))
