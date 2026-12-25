"""L17: scope overlap between two experience revisions."""

from collections.abc import Sequence
from dataclasses import replace

import pytest

from rsi_eda.memory.overlap import Constraint, Gap, Scope, compare_scopes
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Observation,
    Revision,
    validate_revision,
)


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "lt", "lte", "gte", "gt"),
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


def _scope(
    experience_id: str,
    observations: Sequence[Observation],
    registry: FactRegistry,
    *,
    topology: str = "same_net_overlapping_metal",
    rule_bundle: str = "asap7-config-a",
) -> Scope:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": 1,
        "previous_revision": None,
        "status": "recommended",
        "match": {
            "rule_bundle": rule_bundle,
            "physical_relation": "spacing",
            "topology": topology,
            "required_observations": [
                {
                    "fact": item.fact,
                    "operator": item.operator,
                    "value": item.value,
                    "unit": item.unit,
                }
                for item in observations
            ],
        },
        "guidance": {
            "claim": "退让单片金属前先核对有效边",
            "procedure": ["查询有效边及其贡献图形"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": ["evidence-00001" if experience_id == "exp-000001" else "evidence-00002"],
        "change_reason": "新增经验",
    }
    revision = validate_revision(entry, registry)
    return Scope(
        revision=revision,
        action="retreat_right_edge",
        action_object="right_route",
        interval=(0, 18),
        protections=("keep_connection",),
    )


@pytest.mark.parametrize(
    ("left_condition", "right_condition"),
    [
        pytest.param(Observation("gap_dbu", "gte", 4, "dbu"), Observation("gap_dbu", "lt", 4, "dbu"), id="gte-lt"),
        pytest.param(Observation("gap_dbu", "eq", 4, "dbu"), Observation("gap_dbu", "eq", 5, "dbu"), id="eq-eq"),
        pytest.param(Observation("gap_dbu", "eq", 4, "dbu"), Observation("gap_dbu", "gte", 5, "dbu"), id="eq-gte"),
        pytest.param(Observation("gap_dbu", "eq", 4, "dbu"), Observation("gap_dbu", "lt", 4, "dbu"), id="eq-lt"),
        pytest.param(Observation("gap_dbu", "gt", 4, "dbu"), Observation("gap_dbu", "lte", 4, "dbu"), id="gt-lte"),
        pytest.param(
            Observation("edit_side_editable", "eq", True, "bool"),
            Observation("edit_side_editable", "eq", False, "bool"),
            id="bool-eq",
        ),
    ],
)
def test_proved_disjoint(left_condition: Observation, right_condition: Observation) -> None:
    registry = _registry()
    left = _scope("exp-000001", (left_condition,), registry)
    right = _scope("exp-000002", (right_condition,), registry)

    overlap = compare_scopes(left, right, registry)

    assert overlap.outcome == "disjoint"
    assert overlap.gaps == ()
    assert overlap.constraints == (Constraint(left_condition.fact, left_condition, right_condition),)


_REGISTRY = _registry()
_WIDE = Observation("gap_dbu", "gte", 4, "dbu")
_NARROW = Observation("gap_dbu", "lt", 4, "dbu")
_LEFT = _scope("exp-000001", (_WIDE,), _REGISTRY)
_RIGHT = _scope("exp-000002", (_NARROW,), _REGISTRY)
_GAP_SPEC = _REGISTRY.facts["gap_dbu"]
_NO_LT = replace(
    _REGISTRY,
    facts={**_REGISTRY.facts, "gap_dbu": replace(_GAP_SPEC, operators=("eq", "gte"))},
)
_NANOMETER = replace(
    _REGISTRY,
    facts={**_REGISTRY.facts, "gap_dbu": replace(_GAP_SPEC, unit="nm")},
)
_NO_GAP = replace(
    _REGISTRY,
    facts={
        name: spec for name, spec in _REGISTRY.facts.items() if name != "gap_dbu"
    },
)
_TWO_BUNDLES = replace(
    _REGISTRY, rule_bundles=frozenset({"asap7-config-a", "asap7-config-b"})
)


@pytest.mark.parametrize(
    ("left", "right", "registry", "gaps"),
    [
        pytest.param(
            _LEFT,
            replace(_RIGHT, action_object=None),
            _REGISTRY,
            (Gap("exp-000002", "action_object"),),
            id="missing-right-action-object",
        ),
        pytest.param(
            _LEFT,
            replace(_RIGHT, interval=None),
            _REGISTRY,
            (Gap("exp-000002", "interval"),),
            id="missing-right-interval",
        ),
        pytest.param(
            replace(_LEFT, action_object=None),
            _RIGHT,
            _REGISTRY,
            (Gap("exp-000001", "action_object"),),
            id="missing-left-action-object",
        ),
        pytest.param(
            replace(_LEFT, interval=None),
            _RIGHT,
            _REGISTRY,
            (Gap("exp-000001", "interval"),),
            id="missing-left-interval",
        ),
        pytest.param(
            _LEFT,
            replace(_RIGHT, action=None),
            _REGISTRY,
            (Gap("exp-000002", "action"),),
            id="missing-right-action",
        ),
        pytest.param(
            _LEFT,
            replace(_RIGHT, protections=None),
            _REGISTRY,
            (Gap("exp-000002", "protections"),),
            id="missing-right-protections",
        ),
        pytest.param(
            replace(_LEFT, action_object=None),
            replace(_RIGHT, action_object=None),
            _REGISTRY,
            (
                Gap("exp-000001", "action_object"),
                Gap("exp-000002", "action_object"),
            ),
            id="missing-both-action-object",
        ),
        pytest.param(_LEFT, _RIGHT, _NO_LT, (), id="unregistered-operator"),
        pytest.param(_LEFT, _RIGHT, _NANOMETER, (), id="unit-mismatch"),
        pytest.param(_LEFT, _RIGHT, _NO_GAP, (), id="unregistered-fact"),
        pytest.param(
            _LEFT,
            _scope("exp-000002", (_WIDE,), _REGISTRY),
            _REGISTRY,
            (),
            id="different-ids",
        ),
        pytest.param(
            _LEFT,
            _scope("exp-000002", (_WIDE,), _REGISTRY, topology="flat_pair"),
            _REGISTRY,
            (),
            id="different-topology-name",
        ),
        pytest.param(
            _LEFT,
            _scope(
                "exp-000002",
                (_WIDE,),
                _TWO_BUNDLES,
                rule_bundle="asap7-config-b",
            ),
            _TWO_BUNDLES,
            (),
            id="different-rule-bundle",
        ),
        pytest.param(
            _LEFT,
            replace(
                _scope("exp-000002", (_WIDE,), _REGISTRY),
                action="shift_left_route",
            ),
            _REGISTRY,
            (),
            id="different-action",
        ),
        pytest.param(
            _LEFT,
            replace(_RIGHT, action_object="left_route"),
            _REGISTRY,
            (),
            id="different-action-object",
        ),
        pytest.param(
            _LEFT,
            replace(_RIGHT, protections=("keep_connection", "keep_via")),
            _REGISTRY,
            (),
            id="different-protections",
        ),
        pytest.param(
            _LEFT,
            _scope("exp-000002", (Observation("gap_dbu", "lte", 9, "dbu"),), _REGISTRY),
            _REGISTRY,
            (),
            id="overlapping-ranges",
        ),
    ],
)
def test_possible_overlap(
    left: Scope, right: Scope, registry: FactRegistry, gaps: tuple[Gap, ...]
) -> None:
    overlap = compare_scopes(left, right, registry)

    assert overlap.outcome == "possible_overlap"
    assert overlap.constraints == ()
    assert overlap.gaps == gaps
