"""W00: controlled Actor with R99, actual L23 store and L25 retrieval."""
import json
from dataclasses import replace
from pathlib import Path

from test_run import Bench, Recorded, _binding, _budget, _move
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from memory.test_binding import _evaluation_request, _evaluation_setup
else:
    from tests.memory.test_binding import _evaluation_request, _evaluation_setup

from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.repair.diagnose import Opening
from rsi_eda.repair.guidance import Focus, GuidanceBinding, Observation, repair_with_guidance
from rsi_eda.repair.run import replay
from rsi_eda.runtime.binding import Verification
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.rules import RuleBundle, RuleEntry


class TwoRules(Bench):
    def opening(self) -> Opening:
        current = super().opening()
        return replace(current, rules=RuleBundle("b" * 64, "asap7-config-a", {
            "S.1": RuleEntry("spacing", "DBU"), "S.2": RuleEntry("spacing", "DBU"),
        }))

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        current = super().read_back(candidate, verification)
        return replace(current, rules=self.opening().rules)


def locate(opening: Opening, targets: tuple[str, ...]) -> Focus:
    rule, _, key = targets[0].partition("@")
    report = opening.report.report_sha256
    assert report
    target = Target(opening.parent.digest, report, 1, "target", (0, 18), rule)
    facts = LocalFacts(
        1, target.parent_digest, report, opening.rules.version, rule, 4000,
        {opening.rules.version: 4000}, frozenset(), True, "spacing",
        "same_net_overlapping_metal", "left", (), False, False, True, {},
    )
    groups = (("A", "C"), ("B",)) if rule == "S.1" else (("B",), ("R",))
    return Focus(key, target, facts, (Observation("gap_dbu", "spacing", groups, groups[1][0]),))


def plan(tmp_path: Path) -> GuidanceBinding:
    _, store, snapshot, view, digest, commit, _ = _evaluation_setup(tmp_path)
    request = _evaluation_request(view, digest, snapshot=snapshot, commit_id=commit)
    return GuidanceBinding(_binding(strategy="block_progress"), request, store, locate, 3)


def dialogue() -> Recorded:
    measure = "gap=measure(kind='spacing', interval=[0,18], targets=[['A','C'],['B']])\n"
    move = json.loads(_move("B", 4, "S.1@B@117"))
    return Recorded(
        json.dumps({"program": measure}),
        json.dumps({**move, "references": ["exp-000001"]}),
        json.dumps({"stop": "done", "references": ["exp-000001"]}),
    )


def test_guidance_query(tmp_path: Path) -> None:
    binding = plan(tmp_path)
    actor = dialogue()
    out = tmp_path / "run"
    result = repair_with_guidance(binding, actor, TwoRules(tight=True), _budget(), out)
    assert result.trace.accepted == 1 and result.outcome == "PARTIAL"
    before, measured, advanced = [json.loads(x) for x in actor.shown]
    assert "guidance" in before
    assert before["guidance"]["pending"][0]["question"] == "observe gap_dbu"
    assert "第一条经验" not in actor.shown[0]
    assert measured["guidance"]["suggestions"][0]["claim"] == "第一条经验"
    assert "第一条经验" not in actor.shown[2]
    assert advanced["guidance"]["pending"] and advanced["now"]["parent"] == result.parent_digest
    audit = json.loads((out / "guidance.json").read_text())
    assert audit["binding"]["view_id"] == binding.request.view_id
    assert audit["queries_used"] == 3 and result.cost.charged["measure"] == 1
    a, b, c = audit["turns"]
    assert [t["query"]["budget_left"] for t in (a, b, c)] == [2, 1, 0]
    assert a["query"]["target"] == b["query"]["target"]
    assert b["observations"]["gap_dbu"] == 27
    assert "proposed_edit_side_is_editable" not in a["observations"]
    assert b["observations"]["proposed_edit_side_is_editable"] is True
    assert c["query"]["target"]["report_digest"] == result.report_sha256
    assert c["query"]["target"]["rule_id"] == "S.2"
    assert b["cited"] == ["exp-000001"] and b["edits"] and b["advanced"] and b["accepted"]
    assert not b["skills"] and not c["cited"] and c["unavailable"] == ["exp-000001"]
    assert replay(out).ok


def test_guidance_empty(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.memory.view import ViewPolicy, export_view
    from rsi_eda.memory.request import canonical_bytes
    from hashlib import sha256

    root, store, snapshot, view, digest, commit, evidence = _evaluation_setup(tmp_path)
    empty = export_view(snapshot, ViewPolicy(kind="empty"), evidence)
    payload = canonical_bytes(empty)
    (root / "views" / f"{empty.view_id}.json").write_bytes(payload)
    empty_request = _evaluation_request(
        empty, sha256(payload).hexdigest(), snapshot=snapshot, commit_id=commit
    )
    binding = GuidanceBinding(_binding(strategy="block_progress"), empty_request, store, locate, 3)
    actor = dialogue()
    result = repair_with_guidance(binding, actor, TwoRules(tight=True), _budget(), tmp_path / "empty")
    assert all("guidance" not in json.loads(x) for x in actor.shown)
    assert result.trace.accepted == 1 and result.cost.charged["measure"] == 1
    assert replay(tmp_path / "empty").ok

    def conflict(opening: Opening, targets: tuple[str, ...]) -> Focus:
        focus = locate(opening, targets)
        return replace(focus, facts=replace(focus.facts, remote_protected=True))

    request = _evaluation_request(view, digest, snapshot=snapshot, commit_id=commit)
    filtered = replace(binding, request=request, locate=conflict, query_limit=2)
    denied = dialogue()
    other = repair_with_guidance(filtered, denied, TwoRules(tight=True), _budget(), tmp_path / "deny")
    assert actor.shown == denied.shown and result.outcome == other.outcome
    rows = json.loads((tmp_path / "deny/guidance.json").read_text())["turns"]
    assert rows[1]["query"]["rejections"] and rows[2]["query"]["status"] == "exhausted"
    assert not rows[1]["cited"]

    for mode in ("acceptance", "evaluation"):
        bad = replace(request, mode=mode, view_sha256="0" * 64, allow_empty_fallback=True)
        stopped = dialogue()
        with pytest.raises(ValueError, match="INVALID"):
            repair_with_guidance(
                replace(binding, request=bad), stopped, TwoRules(tight=True),
                _budget(), tmp_path / mode,
            )
        assert not stopped.shown and not (tmp_path / mode / "final.gds").exists()


def test_only_current_parent_and_full_interval_can_supply_evidence(tmp_path: Path) -> None:
    bound = plan(tmp_path)
    for label, source in (
        ("short", "measure(kind='spacing', interval=[0,8], targets=[['A','C'],['B']])"),
        ("other", "measure(kind='spacing', interval=[0,18], targets=[['A'],['B']])"),
    ):
        actor = Recorded(json.dumps({"program": source}), json.dumps({"stop": "no evidence"}))
        out = tmp_path / label
        repair_with_guidance(bound, actor, TwoRules(tight=True), _budget(), out)
        assert len(actor.shown) == 2 and "第一条经验" not in actor.shown[1]
        assert not json.loads((out / "guidance.json").read_text())["turns"][1]["observations"]


def test_protected_action_side_cannot_receive_advice(tmp_path: Path) -> None:
    backend = TwoRules(tight=True)
    backend.objects["B"] = replace(backend.objects["B"], protected=True)
    actor = dialogue()
    result = repair_with_guidance(plan(tmp_path), actor, backend, _budget(), tmp_path / "run")
    assert result.trace.accepted == 0
    assert not any("第一条经验" in turn for turn in actor.shown)


def test_positional_execution_and_submit_references_are_separate(tmp_path: Path) -> None:
    move = json.loads(_move("B", 4, "S.1@B@117", apply=False))
    move["program"] = "edit('B', 'right', 4)\nverify()\n"
    recorded = Recorded(
        '{"program":"measure(\'spacing\', [0,18], [[\'A\',\'C\'],[\'B\']])"}',
        json.dumps(move), '{"submit":true,"references":["exp-000001"]}',
    )
    out = tmp_path / "run"
    result = repair_with_guidance(plan(tmp_path), recorded, TwoRules(), _budget(), out)
    assert result.trace.accepted == 1
    audit = json.loads((out / "guidance.json").read_text())
    assert audit["queries_used"] == 2 and len(recorded.shown) == 3
    row = audit["turns"][1]
    assert row["edits"] == [{"id": "B", "side": "right", "delta": 4}]
    assert row["cited"] == [] and row["submit_cited"] == ["exp-000001"]


def test_editable_but_unobserved_side_cannot_unlock_a_claim(tmp_path: Path) -> None:
    binding = plan(tmp_path)
    for name in ("different", "no-side"):
        def unrelated(opening: Opening, targets: tuple[str, ...]) -> Focus:
            where = locate(opening, targets)
            if name == "different":
                return replace(where, observations=(replace(where.observations[0], action_object="R"),))
            return replace(where, observations=(), facts=replace(where.facts, values={"gap_dbu": 27}))

        actor = dialogue()
        repair_with_guidance(
            replace(binding, locate=unrelated), actor, TwoRules(tight=True), _budget(), tmp_path / name
        )
        assert "第一条经验" not in actor.shown[1]
        assert json.loads(actor.shown[1])["guidance"]["pending"]


def test_focus(tmp_path: Path) -> None:
    from rsi_eda.memory.binding import bind
    from rsi_eda.repair.guidance import query_focus

    binding = plan(tmp_path)
    locked = bind(binding.request, binding.store, None)
    bench = TwoRules()
    initial = bench.opening()
    targets = ("S.1@B@117",)
    focus = locate(initial, targets)
    before = query_focus(locked, initial, targets, focus, 2)
    assert before.result.pending and before.result.budget_left == 1
    assert not before.observations
    calls = [{"tool": "measure", "arguments": ["spacing", [0, 18], [["A", "C"], ["B"]]],
              "keywords": {}, "reply": {"outcome": "done", "value": {
                  "parent_digest": initial.parent.digest, "revision": None, "status": "MEASURED",
                  "uncovered": [], "value": 27, "contributors": [{"object_id": "B"}],
              }}}]
    hit = query_focus(locked, initial, targets, focus, 1, calls)
    assert hit.result.suggestions[0].claim == "第一条经验"
    assert hit.observations["gap_dbu"] == 27 and hit.result.budget_left == 0
    assert query_focus(locked, initial, targets, focus, 0, calls).result.status == "exhausted"
    assert not bench.checked and not bench.delivered and not bench.read


def test_invalid_focus(tmp_path: Path) -> None:
    import pytest
    from rsi_eda.memory.binding import bind
    from rsi_eda.repair.guidance import query_focus

    binding = plan(tmp_path)
    request = binding.request
    assert request.snapshot_ref
    initial = TwoRules().opening()
    targets = ("S.1@B@117",)
    focus = locate(initial, targets)
    locked = bind(request, binding.store, None)
    for wrong in (
        replace(locked, retrieval_strategy="unregistered"),
        replace(locked, status="DEGRADED"),
        bind(replace(request, expected_commit="d" * 64), binding.store, None),
        bind(replace(request, snapshot_ref=replace(request.snapshot_ref, sha256="a" * 64)),
             binding.store, None),
    ):
        with pytest.raises(ValueError, match="INVALID"):
            query_focus(wrong, initial, targets, focus, 1)
    for stale in (
        replace(focus, target=replace(focus.target, parent_digest="a" * 64)),
        replace(focus, target=replace(focus.target, report_digest="a" * 64)),
        replace(focus, facts=replace(focus.facts, rule_bundle="unknown")),
        replace(focus, marker_key="unreported"),
    ):
        with pytest.raises(ValueError, match="target"):
            query_focus(locked, initial, (*targets, "S.1@unreported"), stale, 1)


def test_repeated_turns_without_new_observations_reuse_the_query(tmp_path: Path) -> None:
    actor = Recorded(
        json.dumps({"program": "rule('S.1')\n"}),
        '{"program":"measure(\'spacing\', [0,18], [[\'A\',\'C\'],[\'B\']])"}',
        json.dumps(json.loads(_move("B", 4, "S.1@B@117")) | {"references": ["exp-000001"]}),
        json.dumps({"stop": "done"}),
    )
    out = tmp_path / "cached"
    result = repair_with_guidance(plan(tmp_path), actor, TwoRules(tight=True), _budget(), out)
    assert result.trace.accepted == 1
    audit = json.loads((out / "guidance.json").read_text())
    # The rule-only turn adds no observation: the pending query is reused
    # without spending another query, so the measure turn still reaches a hit.
    # Only the three turns that change the focus or its observations charge.
    assert audit["queries_used"] == 3
    shown = [json.loads(item) for item in actor.shown]
    assert shown[0]["guidance"]["pending"]
    assert shown[1]["guidance"]["pending"]
    assert shown[2]["guidance"]["suggestions"][0]["claim"] == "第一条经验"
    charged = [t["query"]["budget_left"] for t in audit["turns"] if t["query"]]
    assert charged[:3] == [2, 2, 1]
    assert charged[0] == charged[1] and charged[2] == charged[1] - 1
