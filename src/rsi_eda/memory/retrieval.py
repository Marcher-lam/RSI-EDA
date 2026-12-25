"""L25: return stable, budgeted target retrieval results."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.binding import Binding
from rsi_eda.memory.match import LocalFacts, MatchDecision, Target, match_target
from rsi_eda.memory.request import canonical_digest

RetrievalStatus = Literal["hit", "miss", "exhausted", "invalid"]

MAX_SUGGESTIONS = 3
MAX_PENDING = 2
SUPPORTED_STRATEGIES = frozenset({"rank-v1"})


@dataclass(frozen=True)
class Suggestion:
    short_id: str
    experience_id: str
    revision: int
    claim: str
    score: int


@dataclass(frozen=True)
class PendingItem:
    short_id: str
    question: str


@dataclass(frozen=True)
class Reminder:
    experience_id: str
    revision: int
    text: str


@dataclass(frozen=True)
class Rejection:
    experience_id: str
    revision: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Retrieval:
    status: RetrievalStatus
    strategy: str
    target: Target
    facts_revision: int
    suggestions: tuple[Suggestion, ...]
    pending: tuple[PendingItem, ...]
    reminders: tuple[Reminder, ...]
    rejections: tuple[Rejection, ...]
    miss_reason: str
    queries_used: int
    budget_left: int
    follow_up: tuple[str, ...]


def _suggestion_key(decision: MatchDecision) -> tuple[int, str, int]:
    revision = decision.revision
    return (
        -len(revision.evidence_refs),
        revision.experience_id,
        revision.revision,
    )


def _id_key(decision: MatchDecision) -> tuple[str, int]:
    revision = decision.revision
    return (revision.experience_id, revision.revision)


def _short_id(prefix: str, value: str) -> str:
    return f"{prefix}{canonical_digest(value)[:6]}"


def _invalid(
    binding: Binding, target: Target, facts: LocalFacts, budget: int, reason: str
) -> Retrieval:
    return Retrieval(
        status="invalid",
        strategy=binding.retrieval_strategy,
        target=target,
        facts_revision=facts.revision,
        suggestions=(),
        pending=(),
        reminders=(),
        rejections=(),
        miss_reason=reason,
        queries_used=0,
        budget_left=max(budget, 0),
        follow_up=("stop: the bound view is not valid for retrieval",),
    )


def retrieve(
    binding: Binding,
    target: Target,
    facts: LocalFacts,
    budget: int,
) -> Retrieval:
    if binding.status != "LOADED":
        return _invalid(
            binding,
            target,
            facts,
            budget,
            f"binding is not loaded ({binding.status}): {binding.reason}",
        )
    if binding.retrieval_strategy not in SUPPORTED_STRATEGIES:
        return _invalid(
            binding,
            target,
            facts,
            budget,
            f"unsupported retrieval strategy {binding.retrieval_strategy!r}",
        )
    if budget <= 0:
        return Retrieval(
            status="exhausted",
            strategy=binding.retrieval_strategy,
            target=target,
            facts_revision=facts.revision,
            suggestions=(),
            pending=(),
            reminders=(),
            rejections=(),
            miss_reason="query budget exhausted; no new query was issued",
            queries_used=0,
            budget_left=0,
            follow_up=("diagnose locally or re-query after the budget is renewed",),
        )
    decisions = [
        match_target(binding, target, facts, revision)
        for revision in binding.entries
    ]
    recommended = sorted(
        (item for item in decisions if item.outcome == "recommended"),
        key=_suggestion_key,
    )
    suggestions = tuple(
        Suggestion(
            short_id=_short_id(
                "E",
                f"{item.revision.experience_id}@{item.revision.revision}",
            ),
            experience_id=item.revision.experience_id,
            revision=item.revision.revision,
            claim=item.revision.guidance.claim,
            score=len(item.revision.evidence_refs),
        )
        for item in recommended[:MAX_SUGGESTIONS]
    )
    questions = sorted(
        {
            question
            for item in decisions
            if item.outcome == "pending"
            for question in item.pending_questions
        }
    )
    pending = tuple(
        PendingItem(short_id=_short_id("Q", question), question=question)
        for question in questions[:MAX_PENDING]
    )
    reminders = tuple(
        Reminder(
            experience_id=item.revision.experience_id,
            revision=item.revision.revision,
            text="; ".join(item.reminders),
        )
        for item in sorted(
            (item for item in decisions if item.outcome == "reminder"),
            key=_id_key,
        )
    )
    rejections = tuple(
        Rejection(
            experience_id=item.revision.experience_id,
            revision=item.revision.revision,
            reasons=item.reasons,
        )
        for item in sorted(
            (item for item in decisions if item.outcome == "filtered"),
            key=_id_key,
        )
    )
    status: RetrievalStatus = "hit" if suggestions else "miss"
    if suggestions:
        miss_reason = ""
    elif pending:
        miss_reason = (
            "no suggestion matched; only pending observation questions remain"
        )
    elif rejections:
        miss_reason = "no experience matched after hard filtering"
    else:
        miss_reason = "no visible experience matched"
    return Retrieval(
        status=status,
        strategy=binding.retrieval_strategy,
        target=target,
        facts_revision=facts.revision,
        suggestions=suggestions,
        pending=pending,
        reminders=reminders,
        rejections=rejections,
        miss_reason=miss_reason,
        queries_used=1,
        budget_left=budget - 1,
        follow_up=(
            ("preview within the bound view before editing",)
            if suggestions
            else ("supplement observations and re-query the same bound view",)
            if pending
            else ("diagnose locally without experience",)
        ),
    )
