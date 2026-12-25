"""L25: return stable, budgeted target retrieval results."""

from dataclasses import replace

from rsi_eda.memory.binding import Binding
from rsi_eda.memory.match import Contributor, LocalFacts, Target
from rsi_eda.memory.retrieval import Retrieval, retrieve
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
            "via_cover_margin_dbu": FactSpec(
                fact="via_cover_margin_dbu",
                value_type="int",
                unit="dbu",
                operators=("gte",),
                source="measure",
                scope="interval",
            ),
            "neighbor_spacing_dbu": FactSpec(
                fact="neighbor_spacing_dbu",
                value_type="int",
                unit="dbu",
                operators=("gte",),
                source="measure",
                scope="interval",
            ),
            "extra_side_is_editable": FactSpec(
                fact="extra_side_is_editable",
                value_type="bool",
                unit="bool",
                operators=("eq",),
                source="permission",
                scope="target",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _revision(
    experience_id: str,
    *,
    revision: int = 1,
    status: str = "recommended",
    extra_observations: tuple[tuple[str, str, int | bool, str], ...] = (),
    claim: str | None = None,
    evidence_refs: tuple[str, ...] = ("evidence-00001",),
) -> Revision:
    observations: list[tuple[str, str, int | bool, str]] = [
        ("gap_dbu", "gte", 4, "dbu"),
        ("overlapping_source_count_on_interval", "gte", 2, "count"),
        ("proposed_edit_side_is_editable", "eq", True, "bool"),
    ]
    observations.extend(extra_observations)
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": None if revision == 1 else revision - 1,
        "status": status,
        "match": {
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
        },
        "guidance": {
            "claim": claim or f"经验命题 {experience_id}",
            "procedure": ["查询有效边及其贡献图形"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": list(evidence_refs),
        "change_reason": "新增经验",
    }
    return validate_revision(entry, _registry())


def _binding(entries: list[Revision], strategy: str = "rank-v1") -> Binding:
    return Binding(
        mode="evaluation",
        commit_id="a" * 64,
        snapshot_id="snap-0001",
        snapshot_sha256="b" * 64,
        view_id="view-0001",
        view_sha256="c" * 64,
        retrieval_strategy=strategy,
        entries=tuple(entries),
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
    values: dict[str, int | bool] | None = None,
) -> LocalFacts:
    return LocalFacts(
        revision=revision,
        parent_digest=parent_digest if parent_digest is not None else "p" * 64,
        report_digest=report_digest if report_digest is not None else "r" * 64,
        rule_bundle="asap7-config-a",
        rule_id="M2.S.1",
        dbu=1000,
        registered_dbu={"asap7-config-a": 1000},
        compatible_bundles=frozenset({"asap7-config-a"}),
        source_permitted=True,
        physical_relation="spacing",
        topology="same_net_overlapping_metal",
        target_net="net-a",
        contributors=(
            Contributor("net-a", (0, 18)),
            Contributor("net-a", (10, 18)),
            Contributor("net-b", (0, 18)),
        ),
        protected=False,
        remote_protected=False,
        placements_modifiable=True,
        values=(
            values
            if values is not None
            else {"gap_dbu": 4, "proposed_edit_side_is_editable": True}
        ),
        context="hierarchical_block",
    )


def _entries() -> list[Revision]:
    return [
        _revision("exp-000004", evidence_refs=("evidence-00001", "evidence-00002")),
        _revision("exp-000002"),
        _revision(
            "exp-000006",
            extra_observations=(("neighbor_spacing_dbu", "gte", 1, "dbu"),),
        ),
        _revision("exp-000001"),
        _revision(
            "exp-000005",
            extra_observations=(("via_cover_margin_dbu", "gte", 1, "dbu"),),
        ),
        _revision(
            "exp-000007",
            extra_observations=(("gap_dbu", "gte", 99, "dbu"),),
        ),
        _revision("exp-000003"),
        _revision(
            "exp-000008",
            extra_observations=(("extra_side_is_editable", "eq", True, "bool"),),
        ),
        _revision("exp-000010", status="pending", claim="待核经验命题"),
    ]


def test_bounded_retrieval() -> None:
    entries = _entries()
    shuffled = _binding(entries)

    result = retrieve(shuffled, _target(), _facts(), budget=5)

    assert result.status == "hit"
    assert result.strategy == "rank-v1"
    assert result.facts_revision == 3
    assert [item.experience_id for item in result.suggestions] == [
        "exp-000004",
        "exp-000001",
        "exp-000002",
    ]
    assert [item.score for item in result.suggestions] == [2, 1, 1]
    assert all(item.revision == 1 for item in result.suggestions)
    assert len({item.short_id for item in result.suggestions}) == 3
    assert all(item.short_id.startswith("E") for item in result.suggestions)
    assert len(result.pending) == 2
    assert [item.question for item in result.pending] == [
        "observe extra_side_is_editable",
        "observe neighbor_spacing_dbu",
    ]
    assert all(item.short_id.startswith("Q") for item in result.pending)
    assert len({item.short_id for item in result.pending}) == 2
    assert [item.experience_id for item in result.rejections] == ["exp-000007"]
    assert "condition not met: gap_dbu" in result.rejections[0].reasons
    assert [item.experience_id for item in result.reminders] == ["exp-000010"]
    assert "待核经验命题" in result.reminders[0].text
    assert result.queries_used == 1
    assert result.budget_left == 4
    assert result.miss_reason == ""
    assert result.follow_up

    reordered = retrieve(
        _binding(list(reversed(entries))), _target(), _facts(), budget=5
    )
    assert reordered.suggestions == result.suggestions
    assert reordered.pending == result.pending
    assert reordered.rejections == result.rejections
    assert reordered.reminders == result.reminders

    supplemented = _facts(
        values={
            "gap_dbu": 4,
            "proposed_edit_side_is_editable": True,
            "neighbor_spacing_dbu": 2,
        }
    )
    requery = retrieve(shuffled, _target(), supplemented, budget=result.budget_left)
    assert [item.question for item in requery.pending] == [
        "observe extra_side_is_editable",
        "observe via_cover_margin_dbu",
    ]
    kept = next(
        item for item in requery.suggestions if item.experience_id == "exp-000002"
    )
    original = next(
        item for item in result.suggestions if item.experience_id == "exp-000002"
    )
    assert kept.short_id == original.short_id


def test_no_padding() -> None:
    conflicting = _binding(
        [
            _revision(
                "exp-000007",
                extra_observations=(("gap_dbu", "gte", 99, "dbu"),),
            ),
            _revision(
                "exp-000009",
                status="retired",
            ),
        ]
    )

    miss = retrieve(conflicting, _target(), _facts(), budget=5)

    assert miss.status == "miss"
    assert miss.suggestions == ()
    assert miss.pending == ()
    assert len(miss.rejections) == 2
    assert miss.miss_reason
    assert "diagnose locally" in " ".join(miss.follow_up)
    assert miss.queries_used == 1
    assert miss.budget_left == 4

    old_parent = retrieve(
        _binding(_entries()),
        _target(),
        _facts(parent_digest="o" * 64),
        budget=5,
    )
    assert old_parent.status == "miss"
    assert old_parent.suggestions == ()
    assert old_parent.pending == ()
    assert all(
        "old parent" in " ".join(item.reasons) for item in old_parent.rejections
    )

    exhausted = retrieve(
        _binding(_entries()),
        _target(),
        _facts(parent_digest="o" * 64),
        budget=0,
    )
    assert exhausted.status == "exhausted"
    assert exhausted.queries_used == 0
    assert exhausted.budget_left == 0
    assert exhausted.suggestions == ()
    assert exhausted.pending == ()
    assert exhausted.rejections == ()
    assert "budget" in exhausted.miss_reason

    hit = retrieve(_binding(_entries()), _target(), _facts(), budget=1)
    assert hit.status == "hit"
    assert hit.queries_used == 1
    assert hit.budget_left == 0

    after = retrieve(_binding(_entries()), _target(), _facts(), budget=hit.budget_left)
    assert after.status == "exhausted"
    assert after.queries_used == 0
    assert after.suggestions == ()

    invalid = Binding(
        mode="evaluation",
        commit_id="a" * 64,
        snapshot_id="snap-0001",
        snapshot_sha256="b" * 64,
        view_id="view-0001",
        view_sha256="c" * 64,
        retrieval_strategy="rank-v1",
        entries=(),
        status="INVALID",
        reason="view digest mismatch",
    )
    broken = retrieve(invalid, _target(), _facts(), budget=5)
    assert broken.status == "invalid"
    assert broken.suggestions == ()
    assert broken.pending == ()
    assert broken.rejections == ()
    assert broken.queries_used == 0
    assert "binding" in broken.miss_reason

    unknown = retrieve(
        _binding(_entries(), strategy="totally-unknown-v9"),
        _target(),
        _facts(),
        budget=5,
    )
    assert unknown.status == "invalid"
    assert unknown.queries_used == 0
    assert "strategy" in unknown.miss_reason
