"""L01: textual experience revision validation."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

ValueKind = Literal["int", "bool"]
Status = Literal["recommended", "pending", "retired"]

_STATUSES: frozenset[str] = frozenset({"recommended", "pending", "retired"})
_EXPERIENCE_ID = re.compile(r"exp-[0-9]{6}")
_EVIDENCE_REF = re.compile(r"evidence-[0-9]{5,}")
_TOP_KEYS = frozenset(
    {
        "format_version",
        "experience_id",
        "revision",
        "previous_revision",
        "status",
        "match",
        "guidance",
        "skill_refs",
        "evidence_refs",
        "change_reason",
    }
)
_MATCH_KEYS = frozenset(
    {
        "rule_bundle",
        "physical_relation",
        "topology",
        "required_observations",
        "interval",
    }
)
_OBSERVATION_KEYS = frozenset({"fact", "operator", "value", "unit"})
_GUIDANCE_KEYS = frozenset({"claim", "procedure", "recheck"})


@dataclass(frozen=True)
class FactSpec:
    fact: str
    value_type: ValueKind
    unit: str
    operators: tuple[str, ...]
    source: str
    scope: str


@dataclass(frozen=True)
class FactRegistry:
    facts: Mapping[str, FactSpec]
    rule_bundles: frozenset[str]


@dataclass(frozen=True)
class Observation:
    fact: str
    operator: str
    value: int | bool
    unit: str


@dataclass(frozen=True)
class Match:
    rule_bundle: str
    physical_relation: str
    topology: str
    required_observations: tuple[Observation, ...]
    interval: tuple[int, int] | None = None


@dataclass(frozen=True)
class Guidance:
    claim: str
    procedure: tuple[str, ...]
    recheck: tuple[str, ...]


@dataclass(frozen=True)
class Revision:
    format_version: int
    experience_id: str
    revision: int
    previous_revision: int | None
    status: Status
    match: Match
    guidance: Guidance
    skill_refs: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    change_reason: str


@dataclass(frozen=True)
class Problem:
    field: str
    reason: str


class RevisionRejected(ValueError):
    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(f"{p.field}: {p.reason}" for p in self.problems))


def _check_keys(
    data: Mapping[str, object],
    allowed: frozenset[str],
    prefix: str,
    problems: list[Problem],
) -> None:
    for key in data:
        if key not in allowed:
            field = f"{prefix}.{key}" if prefix else key
            problems.append(Problem(field, "unknown field"))


def _nonblank(value: object, field: str, problems: list[Problem]) -> str | None:
    if not isinstance(value, str) or not value.strip():
        problems.append(Problem(field, "must be a non-empty string"))
        return None
    return value


def _string_list(
    value: object, field: str, problems: list[Problem], *, nonempty: bool
) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        problems.append(Problem(field, "must be an array"))
        return None
    items: list[str] = []
    valid = True
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            problems.append(Problem(f"{field}[{index}]", "must be a non-empty string"))
            valid = False
            continue
        items.append(item)
    if nonempty and not items and valid:
        problems.append(Problem(field, "must not be empty"))
        return None
    return tuple(items) if valid else None


def _parse_observation(
    raw: object,
    index: int,
    registry: FactRegistry,
    problems: list[Problem],
) -> Observation | None:
    base = f"match.required_observations[{index}]"
    if not isinstance(raw, Mapping):
        problems.append(Problem(base, "must be an object"))
        return None
    data = cast(Mapping[str, object], raw)
    before = len(problems)
    _check_keys(data, _OBSERVATION_KEYS, base, problems)
    fact = data.get("fact")
    if not isinstance(fact, str) or not fact:
        problems.append(Problem(f"{base}.fact", "missing fact name"))
        return None
    spec = registry.facts.get(fact)
    if spec is None:
        problems.append(Problem(f"{base}.fact", f"unregistered observation {fact}"))
        return None
    operator = data.get("operator")
    if not isinstance(operator, str) or operator not in spec.operators:
        problems.append(
            Problem(f"{base}.operator", f"unregistered operator {operator!r}")
        )
        operator = None
    value = data.get("value")
    if spec.value_type == "int":
        if type(value) is not int:
            problems.append(Problem(f"{base}.value", "expected integer DBU value"))
    elif type(value) is not bool:
        problems.append(Problem(f"{base}.value", "expected boolean value"))
    unit_raw = data.get("unit", spec.unit)
    if not isinstance(unit_raw, str) or unit_raw != spec.unit:
        problems.append(
            Problem(f"{base}.unit", f"unit must be {spec.unit!r}, got {unit_raw!r}")
        )
    if len(problems) != before or operator is None:
        return None
    return Observation(
        fact=fact, operator=operator, value=cast(int | bool, value), unit=spec.unit
    )


def _parse_match(
    raw: object, registry: FactRegistry, problems: list[Problem]
) -> Match | None:
    if not isinstance(raw, Mapping):
        problems.append(Problem("match", "must be an object"))
        return None
    data = cast(Mapping[str, object], raw)
    before = len(problems)
    _check_keys(data, _MATCH_KEYS, "match", problems)
    rule_bundle = data.get("rule_bundle")
    if not isinstance(rule_bundle, str) or rule_bundle not in registry.rule_bundles:
        problems.append(
            Problem("match.rule_bundle", f"unregistered rule bundle {rule_bundle!r}")
        )
    relation = _nonblank(
        data.get("physical_relation"), "match.physical_relation", problems
    )
    topology = _nonblank(data.get("topology"), "match.topology", problems)
    raw_observations = data.get("required_observations")
    observations: list[Observation] = []
    if not isinstance(raw_observations, list):
        problems.append(Problem("match.required_observations", "must be an array"))
    else:
        for index, item in enumerate(cast(list[object], raw_observations)):
            parsed = _parse_observation(item, index, registry, problems)
            if parsed is not None:
                observations.append(parsed)
    raw_interval = data.get("interval")
    interval: tuple[int, int] | None = None
    if raw_interval is not None:
        if (
            isinstance(raw_interval, Sequence)
            and not isinstance(raw_interval, (str, bytes))
            and len(raw_interval) == 2
            and type(raw_interval[0]) is int
            and type(raw_interval[1]) is int
            and raw_interval[0] < raw_interval[1]
        ):
            interval = (raw_interval[0], raw_interval[1])
        else:
            problems.append(
                Problem("match.interval", "must be two increasing integers")
            )
    if (
        len(problems) != before
        or relation is None
        or topology is None
        or not isinstance(rule_bundle, str)
    ):
        return None
    return Match(
        rule_bundle=rule_bundle,
        physical_relation=relation,
        topology=topology,
        required_observations=tuple(observations),
        interval=interval,
    )


def _parse_guidance(raw: object, problems: list[Problem]) -> Guidance | None:
    if not isinstance(raw, Mapping):
        problems.append(Problem("guidance", "must be an object"))
        return None
    data = cast(Mapping[str, object], raw)
    before = len(problems)
    _check_keys(data, _GUIDANCE_KEYS, "guidance", problems)
    claim = _nonblank(data.get("claim"), "guidance.claim", problems)
    procedure = _string_list(
        data.get("procedure"), "guidance.procedure", problems, nonempty=True
    )
    recheck = _string_list(
        data.get("recheck"), "guidance.recheck", problems, nonempty=True
    )
    if len(problems) != before or claim is None or procedure is None or recheck is None:
        return None
    return Guidance(claim=claim, procedure=procedure, recheck=recheck)


def validate_revision(
    entry: Mapping[str, object],
    registry: FactRegistry,
    previous: Revision | None = None,
) -> Revision:
    """Validate one textual experience revision against the fact registry."""
    if not isinstance(entry, Mapping):
        raise RevisionRejected((Problem("entry", "must be an object"),))
    data: Mapping[str, object] = entry
    problems: list[Problem] = []
    _check_keys(data, _TOP_KEYS, "", problems)

    format_version = data.get("format_version")
    if type(format_version) is not int or format_version != 1:
        problems.append(Problem("format_version", "unsupported format version"))

    experience_id = data.get("experience_id")
    if not isinstance(experience_id, str) or not _EXPERIENCE_ID.fullmatch(experience_id):
        problems.append(Problem("experience_id", "invalid stable experience id"))
        experience_id = None

    revision_raw = data.get("revision")
    revision_number: int | None = None
    if type(revision_raw) is int and revision_raw >= 1:
        revision_number = revision_raw
    else:
        problems.append(Problem("revision", "must be a positive integer"))

    previous_raw = data.get("previous_revision")
    previous_number: int | None = None
    if previous_raw is None:
        if revision_number is not None and revision_number != 1:
            problems.append(
                Problem("previous_revision", "revision above 1 requires a previous number")
            )
    elif type(previous_raw) is int and previous_raw >= 1:
        previous_number = previous_raw
        if revision_number is not None and revision_number != previous_number + 1:
            problems.append(
                Problem("revision", "must continue the previous revision number")
            )
    else:
        problems.append(
            Problem("previous_revision", "must be null or a positive integer")
        )

    if previous is not None:
        if experience_id is not None and previous.experience_id != experience_id:
            problems.append(
                Problem("experience_id", "must continue the same stable id")
            )
        if previous_number is not None and previous.revision != previous_number:
            problems.append(
                Problem("previous_revision", "must equal the previous revision number")
            )
        if revision_number is not None and revision_number != previous.revision + 1:
            problems.append(Problem("revision", "must advance the previous revision"))

    status_raw = data.get("status")
    if not isinstance(status_raw, str) or status_raw not in _STATUSES:
        problems.append(Problem("status", f"unknown status {status_raw!r}"))
        status: Status | None = None
    else:
        status = cast(Status, status_raw)

    match = _parse_match(data.get("match"), registry, problems)
    guidance = _parse_guidance(data.get("guidance"), problems)

    skill_refs_raw = data.get("skill_refs")
    if not isinstance(skill_refs_raw, list):
        problems.append(Problem("skill_refs", "must be an array"))
    elif skill_refs_raw:
        problems.append(Problem("skill_refs", "skill references are not supported yet"))

    evidence_raw = data.get("evidence_refs")
    evidence_refs: tuple[str, ...] | None = None
    if not isinstance(evidence_raw, list) or not evidence_raw:
        problems.append(Problem("evidence_refs", "must be a non-empty array"))
    else:
        refs: list[str] = []
        for index, item in enumerate(cast(list[object], evidence_raw)):
            if not isinstance(item, str) or not _EVIDENCE_REF.fullmatch(item):
                problems.append(
                    Problem(f"evidence_refs[{index}]", "invalid evidence reference")
                )
            else:
                refs.append(item)
        if len(refs) == len(evidence_raw):
            evidence_refs = tuple(refs)

    change_reason = _nonblank(data.get("change_reason"), "change_reason", problems)

    if (
        problems
        or experience_id is None
        or revision_number is None
        or status is None
        or match is None
        or guidance is None
        or evidence_refs is None
        or change_reason is None
    ):
        raise RevisionRejected(problems)
    return Revision(
        format_version=1,
        experience_id=experience_id,
        revision=revision_number,
        previous_revision=previous_number,
        status=status,
        match=match,
        guidance=guidance,
        skill_refs=(),
        evidence_refs=evidence_refs,
        change_reason=change_reason,
    )


def revision_to_json(value: Revision) -> dict[str, object]:
    match_payload: dict[str, object] = {
        "rule_bundle": value.match.rule_bundle,
        "physical_relation": value.match.physical_relation,
        "topology": value.match.topology,
        "required_observations": [
            {
                "fact": item.fact,
                "operator": item.operator,
                "value": item.value,
                "unit": item.unit,
            }
            for item in value.match.required_observations
        ],
    }
    if value.match.interval is not None:
        match_payload["interval"] = list(value.match.interval)
    return {
        "format_version": value.format_version,
        "experience_id": value.experience_id,
        "revision": value.revision,
        "previous_revision": value.previous_revision,
        "status": value.status,
        "match": match_payload,
        "guidance": {
            "claim": value.guidance.claim,
            "procedure": list(value.guidance.procedure),
            "recheck": list(value.guidance.recheck),
        },
        "skill_refs": list(value.skill_refs),
        "evidence_refs": list(value.evidence_refs),
        "change_reason": value.change_reason,
    }


def revision_to_bytes(value: Revision) -> bytes:
    payload = revision_to_json(value)
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
