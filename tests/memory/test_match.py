"""L24: filter recommended experiences by local target evidence."""

from collections.abc import Callable, Mapping
from dataclasses import replace

import pytest

from rsi_eda.memory.binding import Binding
from rsi_eda.memory.match import Contributor, LocalFacts, Target, match_target
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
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
                operators=("eq", "gte", "lte"),
                source="measure",
                scope="interval",
            ),
            "overlapping_source_count_on_interval": FactSpec(
                fact="overlapping_source_count_on_interval",
                value_type="int",
                unit="count",
                operators=("eq", "gte"),
                source="measure",
                scope="interval",
            ),
            "proposed_edit_side_is_editable": FactSpec(
                fact="proposed_edit_side_is_editable",
                value_type="bool",
                unit="bool",
                operators=("eq",),
                source="permission",
                scope="target",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a", "asap7-config-b"}),
    )


def _revision(
    *,
    status: str = "recommended",
    observations: tuple[tuple[str, str, int | bool, str], ...] = (
        ("gap_dbu", "gte", 4, "dbu"),
        ("overlapping_source_count_on_interval", "gte", 2, "count"),
        ("proposed_edit_side_is_editable", "eq", True, "bool"),
    ),
    interval: tuple[int, int] | None = None,
) -> Revision:
    match: dict[str, object] = {
        "rule_bundle": "asap7-config-a",
        "physical_relation": "spacing",
        "topology": "same_net_overlapping_metal",
        "required_observations": [
            {
                "fact": fact,
                "operator": operator,
                "value": value,
                "unit": unit,
            }
            for fact, operator, value, unit in observations
        ],
    }
    if interval is not None:
        match["interval"] = list(interval)
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": "exp-000001",
        "revision": 2,
        "previous_revision": 1,
        "status": status,
        "match": match,
        "guidance": {
            "claim": "退让单片金属前先核对有效边",
            "procedure": ["查询有效边及其贡献图形", "预演后复测同一区间"],
            "recheck": ["目标间距", "通孔覆盖", "要求保持的连接"],
        },
        "skill_refs": [],
        "evidence_refs": ["evidence-00001"],
        "change_reason": "收窄到同网重叠且多贡献者范围",
    }
    return validate_revision(entry, _registry())


def _binding(revision: Revision) -> Binding:
    return Binding(
        mode="acceptance",
        commit_id="a" * 64,
        snapshot_id="snap-0001",
        snapshot_sha256="b" * 64,
        view_id="view-0001",
        view_sha256="c" * 64,
        retrieval_strategy="rank-v1",
        entries=(revision,),
        status="LOADED",
        reason="",
    )


def _target() -> Target:
    return Target(
        parent_digest="p" * 64,
        report_digest="r" * 64,
        revision=3,
        marker_role="target",
        interval=(0, 18),
        rule_id="M2.S.1",
    )


def _facts(
    *,
    revision: int = 3,
    parent_digest: str | None = None,
    report_digest: str | None = None,
    rule_bundle: str = "asap7-config-a",
    rule_id: str = "M2.S.1",
    dbu: int = 1000,
    registered_dbu: Mapping[str, int] | None = None,
    compatible_bundles: frozenset[str] | None = None,
    source_permitted: bool = True,
    physical_relation: str = "spacing",
    topology: str = "same_net_overlapping_metal",
    target_net: str = "net-a",
    contributors: tuple[Contributor, ...] | None = None,
    protected: bool = False,
    remote_protected: bool = False,
    via_protected: bool = False,
    placements_modifiable: bool = True,
    values: Mapping[str, int | bool] | None = None,
    context: str = "hierarchical_block",
) -> LocalFacts:
    return LocalFacts(
        revision=revision,
        parent_digest=parent_digest if parent_digest is not None else "p" * 64,
        report_digest=report_digest if report_digest is not None else "r" * 64,
        rule_bundle=rule_bundle,
        rule_id=rule_id,
        dbu=dbu,
        registered_dbu=(
            registered_dbu
            if registered_dbu is not None
            else {"asap7-config-a": 1000}
        ),
        compatible_bundles=(
            compatible_bundles
            if compatible_bundles is not None
            else frozenset({"asap7-config-a"})
        ),
        source_permitted=source_permitted,
        physical_relation=physical_relation,
        topology=topology,
        target_net=target_net,
        contributors=(
            contributors
            if contributors is not None
            else (
                Contributor("net-a", (0, 18)),
                Contributor("net-a", (10, 18)),
                Contributor("net-b", (0, 18)),
            )
        ),
        protected=protected,
        remote_protected=remote_protected,
        via_protected=via_protected,
        placements_modifiable=placements_modifiable,
        values=values
        if values is not None
        else {"gap_dbu": 4, "proposed_edit_side_is_editable": True},
        context=context,
    )


def test_local_flat_match() -> None:
    revision = _revision()
    binding = _binding(revision)
    target = _target()
    facts = _facts()

    decision = match_target(binding, target, facts, revision)

    assert decision.outcome == "recommended"
    assert decision.revision == revision
    assert decision.facts_revision == 3
    assert decision.reasons == ()
    assert decision.pending_questions == ()
    assert decision.reminders == ()
    assert decision.observations["gap_dbu"] == 4
    assert decision.observations["overlapping_source_count_on_interval"] == 2
    assert decision.observations["proposed_edit_side_is_editable"] is True


@pytest.mark.parametrize(
    ("revision", "facts", "outcome", "keyword"),
    [
        pytest.param(
            "recommended",
            lambda: _facts(dbu=2000),
            "filtered",
            "DBU",
            id="dbu-changed",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(
                rule_bundle="asap7-config-b",
                registered_dbu={"asap7-config-a": 1000, "asap7-config-b": 1000},
                compatible_bundles=frozenset(),
            ),
            "filtered",
            "rule bundle",
            id="rule-not-registered",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(rule_bundle="asap7-config-z"),
            "filtered",
            "not registered",
            id="current-rule-bundle-unregistered",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(registered_dbu={}),
            "filtered",
            "DBU",
            id="dbu-unregistered",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(remote_protected=True),
            "filtered",
            "remote",
            id="remote-protected",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(placements_modifiable=False),
            "filtered",
            "modifiable",
            id="placements-not-modifiable",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(protected=True),
            "filtered",
            "protected",
            id="target-protected",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(via_protected=True),
            "filtered",
            "VIA",
            id="via-protected",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(parent_digest="o" * 64),
            "filtered",
            "old parent",
            id="stale-parent",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(report_digest="x" * 64),
            "filtered",
            "old parent",
            id="stale-report",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(revision=2),
            "filtered",
            "revision",
            id="stale-draft-revision",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(rule_id="M2.S.2"),
            "filtered",
            "rule identity",
            id="rule-id-mismatch",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(topology="flat_pair"),
            "filtered",
            "topology",
            id="topology-mismatch",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(physical_relation="width"),
            "filtered",
            "physical relation",
            id="physical-relation-mismatch",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(source_permitted=False),
            "filtered",
            "source",
            id="source-not-permitted",
        ),
        pytest.param(
            "retired",
            lambda: _facts(),
            "filtered",
            "retired",
            id="retired-status",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(
                values={"gap_dbu": 2, "proposed_edit_side_is_editable": True}
            ),
            "filtered",
            "condition not met",
            id="condition-not-met",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(values={"gap_dbu": 4}),
            "pending",
            "proposed_edit_side_is_editable",
            id="action-side-unknown",
        ),
        pytest.param(
            "recommended",
            lambda: _facts(values={"proposed_edit_side_is_editable": True}),
            "pending",
            "gap_dbu",
            id="missing-observation-not-false",
        ),
        pytest.param(
            "pending",
            lambda: _facts(),
            "reminder",
            "reminder",
            id="pending-conditional-reminder",
        ),
    ],
)
def test_hard_filter(
    revision: str,
    facts: Callable[[], LocalFacts],
    outcome: str,
    keyword: str,
) -> None:
    target_revision = _revision(status=revision)
    local_facts = facts()

    decision = match_target(
        _binding(target_revision), _target(), local_facts, target_revision
    )

    assert decision.outcome == outcome
    if outcome == "filtered":
        assert keyword in " ".join(decision.reasons)
        assert decision.pending_questions == ()
    elif outcome == "pending":
        assert keyword in " ".join(decision.pending_questions)
        assert decision.reasons == ()
    elif outcome == "reminder":
        assert keyword in " ".join(decision.reasons + decision.reminders)
        assert decision.reminders == (target_revision.guidance.claim,)
        assert decision.reasons == (
            "pending revision is only a conditional reminder, not a positive fix",
        )
    else:
        pytest.fail(f"unexpected outcome {outcome}")


def test_interval_scope_filter() -> None:
    revision = _revision(interval=(18, 36))
    binding = _binding(revision)

    outside = match_target(binding, _target(), _facts(), revision)
    assert outside.outcome == "filtered"
    assert "interval" in " ".join(outside.reasons)

    inside = match_target(
        binding,
        replace(_target(), interval=(20, 30)),
        _facts(
            contributors=(
                Contributor("net-a", (20, 30)),
                Contributor("net-a", (22, 30)),
            )
        ),
        revision,
    )
    assert inside.outcome == "recommended"

    boundary = match_target(
        binding,
        replace(_target(), interval=(18, 36)),
        _facts(
            contributors=(
                Contributor("net-a", (18, 36)),
                Contributor("net-a", (20, 36)),
            )
        ),
        revision,
    )
    assert boundary.outcome == "recommended"


def test_binding_and_role_filters() -> None:
    revision = _revision()
    target = _target()
    facts = _facts()

    invalid = replace(_binding(revision), status="INVALID")
    decision = match_target(invalid, target, facts, revision)
    assert decision.outcome == "filtered"
    assert "binding" in " ".join(decision.reasons)

    other = replace(
        _binding(revision),
        entries=(replace(revision, previous_revision=1),),
        status="LOADED",
    )
    decision = match_target(_binding(revision), target, facts, _revision())
    assert decision.outcome == "recommended"
    hidden = replace(_binding(revision), entries=())
    decision = match_target(hidden, target, facts, revision)
    assert decision.outcome == "filtered"
    assert "visible" in " ".join(decision.reasons)

    context_target = replace(_target(), marker_role="context")
    decision = match_target(_binding(revision), context_target, facts, revision)
    assert decision.outcome == "filtered"
    assert "marker role" in " ".join(decision.reasons)
    assert other.status == "LOADED"
