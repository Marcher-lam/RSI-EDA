"""L01: typed revision validation for textual experience entries."""

from typing import cast

import pytest

from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    RevisionRejected,
    validate_revision,
)


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "gte", "lte"),
                source="measure",
                scope="interval",
            ),
            "edit_side_editable": FactSpec(
                fact="edit_side_editable",
                value_type="bool",
                unit="bool",
                operators=("eq",),
                source="permission",
                scope="target",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": "exp-000017",
        "revision": 1,
        "previous_revision": None,
        "status": "pending",
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "dbu"},
                {"fact": "edit_side_editable", "operator": "eq", "value": True},
            ],
        },
        "guidance": {
            "claim": "退让单片金属不保证合并后的有效边等量退让。",
            "procedure": ["查询有效边及其贡献图形", "预演后复测同一区间"],
            "recheck": ["目标间距", "通孔覆盖", "要求保持的连接"],
        },
        "skill_refs": [],
        "evidence_refs": ["evidence-00182"],
        "change_reason": "新增同网重叠场景的经验。",
    }
    entry.update(overrides)
    return entry


def test_typed_revision() -> None:
    registry = _registry()
    first = validate_revision(_entry(), registry, None)
    assert isinstance(first, Revision)
    assert first.experience_id == "exp-000017"
    assert first.revision == 1
    assert first.previous_revision is None
    assert first.status == "pending"
    assert first.match.rule_bundle == "asap7-config-a"
    assert first.match.required_observations[0].fact == "gap_dbu"
    assert first.match.required_observations[0].unit == "dbu"
    assert first.match.required_observations[0].value == 4
    assert type(first.match.required_observations[0].value) is int
    assert first.match.required_observations[1].value is True
    assert first.guidance.recheck == ("目标间距", "通孔覆盖", "要求保持的连接")
    assert first.skill_refs == ()
    assert first.evidence_refs == ("evidence-00182",)

    second_entry = _entry(revision=2, previous_revision=1, status="recommended")
    second = validate_revision(second_entry, registry, first)
    assert isinstance(second, Revision)
    assert second.experience_id == "exp-000017"
    assert second.revision == 2
    assert second.previous_revision == 1
    assert second.status == "recommended"


def _with_observations(observations: list[object]) -> dict[str, object]:
    entry = _entry()
    match = cast(dict[str, object], entry["match"])
    match["required_observations"] = observations
    return entry


def test_unknown_predicate() -> None:
    registry = _registry()

    bad_fact = _with_observations(
        [{"fact": "unknown_gap", "operator": "gte", "value": 4}]
    )
    with pytest.raises(RevisionRejected) as info:
        validate_revision(bad_fact, registry)
    assert [p.field for p in info.value.problems] == [
        "match.required_observations[0].fact"
    ]
    assert "unregistered observation" in info.value.problems[0].reason

    bad_unit = _with_observations(
        [{"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "nm"}]
    )
    with pytest.raises(RevisionRejected) as info:
        validate_revision(bad_unit, registry)
    assert [p.field for p in info.value.problems] == [
        "match.required_observations[0].unit"
    ]

    bad_operator = _with_observations(
        [{"fact": "gap_dbu", "operator": "matches", "value": 4, "unit": "dbu"}]
    )
    with pytest.raises(RevisionRejected) as info:
        validate_revision(bad_operator, registry)
    assert [p.field for p in info.value.problems] == [
        "match.required_observations[0].operator"
    ]

    combined = _with_observations(
        [
            {"fact": "unknown_gap", "operator": "gte", "value": 4},
            {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "nm"},
            {"fact": "gap_dbu", "operator": "matches", "value": 4, "unit": "dbu"},
        ]
    )
    with pytest.raises(RevisionRejected) as info:
        validate_revision(combined, registry)
    assert {p.field for p in info.value.problems} == {
        "match.required_observations[0].fact",
        "match.required_observations[1].unit",
        "match.required_observations[2].operator",
    }
