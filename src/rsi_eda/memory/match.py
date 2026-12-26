"""L24: filter recommended experiences by local target evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.binding import Binding
from rsi_eda.memory.revision import Revision

MatchOutcome = Literal["recommended", "reminder", "pending", "filtered"]


@dataclass(frozen=True)
class Target:
    parent_digest: str
    report_digest: str
    revision: int
    marker_role: str
    interval: tuple[int, int]
    rule_id: str


@dataclass(frozen=True)
class Contributor:
    net: str
    interval: tuple[int, int]


@dataclass(frozen=True)
class LocalFacts:
    revision: int
    parent_digest: str
    report_digest: str
    rule_bundle: str
    rule_id: str
    dbu: int
    registered_dbu: Mapping[str, int]
    compatible_bundles: frozenset[str]
    source_permitted: bool
    physical_relation: str
    topology: str
    target_net: str
    contributors: tuple[Contributor, ...]
    protected: bool
    remote_protected: bool
    placements_modifiable: bool
    values: Mapping[str, int | bool]
    context: str = ""
    via_protected: bool = False


@dataclass(frozen=True)
class MatchDecision:
    outcome: MatchOutcome
    revision: Revision
    facts_revision: int
    reasons: tuple[str, ...]
    pending_questions: tuple[str, ...]
    observations: Mapping[str, int | bool]
    reminders: tuple[str, ...] = ()


def _contributor_count(target: Target, facts: LocalFacts) -> int:
    low, high = target.interval
    count = 0
    for contributor in facts.contributors:
        if contributor.net != facts.target_net:
            continue
        c_low, c_high = contributor.interval
        if c_low < high and low < c_high:
            count += 1
    return count


def _observed(
    fact: str, target: Target, facts: LocalFacts
) -> int | bool | None:
    if fact == "overlapping_source_count_on_interval":
        return _contributor_count(target, facts)
    return facts.values.get(fact)


def _satisfies(observation_value: int | bool, operator: str, value: int | bool) -> bool:
    if operator == "eq":
        return type(observation_value) is type(value) and observation_value == value
    if type(observation_value) is not int or type(value) is not int:
        return False
    if operator == "gte":
        return observation_value >= value
    if operator == "gt":
        return observation_value > value
    if operator == "lte":
        return observation_value <= value
    if operator == "lt":
        return observation_value < value
    return False


def _hard_filter_reasons(
    binding: Binding,
    target: Target,
    facts: LocalFacts,
    revision: Revision,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if binding.status != "LOADED":
        reasons.append("binding is not loaded; suggestions are not visible")
    if revision not in binding.entries:
        reasons.append("revision is not visible in the bound view")
    if (
        facts.parent_digest != target.parent_digest
        or facts.report_digest != target.report_digest
    ):
        reasons.append("facts reference an old parent or formal report")
    if facts.revision != target.revision:
        reasons.append(
            "draft facts revision does not match the accepted parent revision"
        )
    if facts.rule_id != target.rule_id:
        reasons.append("rule identity differs from the registered rule")
    if target.marker_role != "target":
        reasons.append(
            f"marker role {target.marker_role!r} is not a target marker"
        )
    current_registered = facts.registered_dbu.get(facts.rule_bundle)
    if current_registered is None or current_registered != facts.dbu:
        reasons.append(
            "rule DBU changed or is not registered for the current rule bundle"
        )
    if revision.match.rule_bundle != facts.rule_bundle:
        if revision.match.rule_bundle not in facts.compatible_bundles:
            reasons.append(
                f"rule bundle {revision.match.rule_bundle!r} has no registered "
                "compatibility"
            )
        registered = facts.registered_dbu.get(revision.match.rule_bundle)
        if registered is None or registered != facts.dbu:
            reasons.append(
                "rule DBU changed or is not registered for the experience bundle"
            )
    if not facts.source_permitted:
        reasons.append("evidence source is not permitted for recommendation")
    if revision.match.physical_relation != facts.physical_relation:
        reasons.append("physical relation differs from the experience scope")
    if revision.match.topology != facts.topology:
        reasons.append("local topology differs from the experience scope")
    if revision.match.interval is not None:
        scope_low, scope_high = revision.match.interval
        target_low, target_high = target.interval
        if not (scope_low <= target_low and target_high <= scope_high):
            reasons.append(
                "target interval is outside the experience scope"
            )
    if facts.protected:
        reasons.append("target object is protected")
    if facts.via_protected:
        reasons.append("VIA overlap is protected")
    if facts.remote_protected or not facts.placements_modifiable:
        reasons.append(
            "remote instances are protected or not all placements are modifiable"
        )
    if revision.status == "retired":
        reasons.append("retired experience is not recommended")
    return tuple(reasons)


def match_target(
    binding: Binding,
    target: Target,
    facts: LocalFacts,
    revision: Revision,
) -> MatchDecision:
    hard = _hard_filter_reasons(binding, target, facts, revision)
    if hard:
        return MatchDecision(
            "filtered", revision, facts.revision, hard, (), {}
        )
    observations: dict[str, int | bool] = {}
    pending: list[str] = []
    reasons: list[str] = []
    for condition in revision.match.required_observations:
        observed = _observed(condition.fact, target, facts)
        if observed is None:
            pending.append(f"observe {condition.fact}")
            continue
        observations[condition.fact] = observed
        if not _satisfies(observed, condition.operator, condition.value):
            reasons.append(f"condition not met: {condition.fact}")
    if reasons:
        return MatchDecision(
            "filtered", revision, facts.revision, tuple(reasons), (), observations
        )
    if pending:
        return MatchDecision(
            "pending",
            revision,
            facts.revision,
            (),
            tuple(pending),
            observations,
        )
    if revision.status == "pending":
        return MatchDecision(
            "reminder",
            revision,
            facts.revision,
            ("pending revision is only a conditional reminder, not a positive fix",),
            (),
            observations,
            (revision.guidance.claim,),
        )
    return MatchDecision("recommended", revision, facts.revision, (), (), observations)
