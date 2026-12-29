"""R99: the real Block5 backend books its sanity and checks D10 evidence (offline).

No container is started here: the runtime is replaced or not reached, the
ledger is an in-memory M10 ledger, and the fixtures are temp files.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal
from xml.etree import ElementTree as ET

import klayout.db as db
import pytest

import rsi_eda.repair.block_backend as block_backend

from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.connectivity import RouteCheck
from rsi_eda.block.environment import InstallCheck, Installation
from rsi_eda.block.materialize import BlockCandidate
from rsi_eda.block.normalize import OfficialReport, normalize_block
from rsi_eda.block.sanity import ProcessResult, SanityCheck
from rsi_eda.block.script import ScriptIndex, parse_script
from rsi_eda.block.verify import BlockContext, BlockDrcEvidence, BlockParent
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import Answer, ApiBudget, RecordedDecision, Request, Session, ask
from rsi_eda.repair.initial import Assignment, classify_task
from rsi_eda.repair.diagnose import Opening, RepairBudget, RepairTrace, diagnose
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.preview import Draft, Limits, Parent, draft_identity, preview
from rsi_eda.tools.rules import RuleBundle, RuleEntry
from rsi_eda.repair.block_backend import (
    BLOCK5_ROUTES,
    BlockBackend,
    RouteRequirement,
    SanityOutcome,
    booked_sanity,
    formal_verification,
    install_checks,
    install_problem,
    route_check,
)
from rsi_eda.runtime.budget import Charge, Ledger, reserve

_CASE = "Block5"


def _charge() -> Charge:
    return Charge(
        resource="api",
        run_id="run-1",
        task_id="task-1",
        revision=1,
        attempt_id=1,
        event_id="task-1",
        purpose="repair",
    )


def _sanity(
    status: Literal["PASSED", "REJECTED", "UNVERIFIED"] = "PASSED", reason: str = ""
) -> SanityCheck:
    return SanityCheck(
        status=status,
        reason=reason,
        command=("klayout", "-b"),
        exit_code=0 if status == "PASSED" else 1,
        log_path=None,
        log_sha256=None,
        json_path=None,
        json_sha256=None,
        inputs=MappingProxyType({}),
        passed=status == "PASSED",
        connectivity_preserved=status == "PASSED",
        seeds_checked=3,
        details="",
    )


def test_booked_sanity_books_its_launch_and_completion() -> None:
    ledger = Ledger("task", {"sanity": 1})
    check = _sanity()

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: lambda: check),
    )

    assert outcome == SanityOutcome(check, "")
    events = ledger.events
    assert [event.state for event in events] == [
        "reserved", "charged", "started", "completed"
    ]
    assert {event.request.resource for event in events} == {"sanity"}
    assert {event.request.event_id for event in events} == {"task-1:1.sanity"}
    assert ledger.balance("sanity").charged == 1
    assert ledger.balance("sanity").completed == 1


def test_sanity_with_zero_quota_is_not_booked_and_launches_nothing() -> None:
    ledger = Ledger("task", {"sanity": 0})
    launches: list[int] = []

    def call() -> SanityCheck:
        launches.append(1)
        return _sanity()

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: call),
    )

    assert outcome.check is None and "not booked" in outcome.problem
    assert launches == []
    assert [event.state for event in ledger.events] == ["denied"]
    assert ledger.balance("sanity").charged == 0
    assert ledger.balance("sanity").reserved == 0


def test_a_failed_sanity_is_settled_as_failed() -> None:
    ledger = Ledger("task", {"sanity": 1})

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: lambda: _sanity("REJECTED", "connectivity broken")),
    )

    assert outcome.check is not None and outcome.check.status == "REJECTED"
    assert outcome.problem == ""
    assert [event.state for event in ledger.events] == [
        "reserved", "charged", "started", "failed"
    ]
    assert ledger.events[-1].reason == "connectivity broken"
    assert ledger.balance("sanity").failed == 1
    assert ledger.balance("sanity").completed == 0


def test_a_sanity_that_does_not_start_is_recorded_as_not_started() -> None:
    ledger = Ledger("task", {"sanity": 1})

    def broke(timeout: float | None) -> Callable[[], SanityCheck]:
        raise RuntimeError("docker missing")

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(broke),
    )

    assert outcome.check is None
    assert "did not start" in outcome.problem and "RuntimeError" in outcome.problem
    assert [event.state for event in ledger.events] == [
        "reserved", "charged", "not_started"
    ]
    assert ledger.balance("sanity").not_started == 1
    assert ledger.balance("sanity").charged == 1


def test_a_sanity_that_cannot_be_launched_releases_its_reservation() -> None:
    ledger = Ledger("task", {"sanity": 1})
    launches: list[int] = []

    def call() -> SanityCheck:
        launches.append(1)
        return _sanity()

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: call), ready=lambda: "missing candidate inputs",
    )

    assert outcome.check is None and "not launched" in outcome.problem
    assert launches == []
    assert [event.state for event in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("sanity").charged == 0
    assert ledger.balance("sanity").reserved == 0


def _empty_index() -> ScriptIndex:
    return ScriptIndex(
        top_cell="Block5",
        dbu=0.00025,
        cells=MappingProxyType({}),
        placements=(),
        write_path=None,
        write_line=None,
        write_span=None,
        issues=(),
    )


def test_a_required_lvs_without_its_own_evidence_is_unverified() -> None:
    reference, candidate = _empty_index(), _empty_index()

    required = route_check(
        reference, candidate, RouteRequirement(require_lvs=True, lvs_evidence=None)
    )
    assert (required.status, required.lvs, required.commit_allowed) == (
        "UNVERIFIED",
        "missing",
        False,
    )
    assert required.reason == "missing lvs evidence"

    with_evidence = route_check(
        reference, candidate,
        RouteRequirement(require_lvs=True, lvs_evidence="independent-lvs-run-1"),
    )
    assert (with_evidence.status, with_evidence.lvs) == ("PASSED", "declared")

    assert BLOCK5_ROUTES == RouteRequirement(require_lvs=False, lvs_evidence=None)
    assert BLOCK5_ROUTES.extraction().lvs_evidence is None
    frozen = route_check(reference, candidate, BLOCK5_ROUTES)
    assert (frozen.status, frozen.lvs, frozen.commit_allowed) == (
        "PASSED",
        "not_required",
        True,
    )


def _bench(root: Path) -> AssetSet:
    content = {
        "testcase/asap7/asap7.lydrc": b"deck-bytes",
        f"testcase/asap7/block/layout_script/{_CASE}.py": b"original-script",
        f"testcase/asap7/block/gds/{_CASE}.gds": b"original-gds",
        f"testcase/asap7/block/drc_report/{_CASE}.drc.json": b"report-bytes",
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return inventory(root, _CASE)


def _installation(
    assets: AssetSet,
    *,
    digest: str = "sha256:dfe68653956793886ac9b3725cc4402a85a10bd6cb335c44aa529e514c742195",
    klayout: str = "0.30.1",
) -> Installation:
    return Installation(
        image_tag="rsi-eda-dac26-test:latest",
        image_digest=digest,
        klayout_version=klayout,
        python_version="3.6.8",
        dependencies=(
            ("lxml", "4.2.3.0"),
            ("networkx", "2.5.1"),
            ("shapely", "1.8.5.post1"),
        ),
        benchmark_arg=str(assets.root),
        fixed_deck_sha256=assets.entries["deck"].sha256 or "",
        read_only=True,
        network_disabled=True,
    )


def test_an_image_or_tool_identity_that_does_not_match_is_refused(tmp_path: Path) -> None:
    assets = _bench(tmp_path / "bench")
    expected = _installation(assets)
    same = {"RSI-EDA:before": expected, "RSI-EDA:after": expected}
    checks = install_checks(assets, expected, same)
    assert [check.valid for check in checks] == [True, True]
    assert install_problem(checks) == ""

    other_digest = replace(expected, image_digest="sha256:" + "0" * 64)
    mismatched = install_checks(
        assets, expected, {"RSI-EDA:before": other_digest, "RSI-EDA:after": expected}
    )
    problem = install_problem(mismatched)
    assert "mismatch.image_digest@before" in problem

    other_tool = replace(expected, klayout_version="0.30.2")
    tools = install_checks(
        assets, expected, {"RSI-EDA:before": expected, "RSI-EDA:after": other_tool}
    )
    assert "mismatch.klayout_version@after" in install_problem(tools)

    kwargs: dict[str, Any] = dict(
        assets=assets, index=None, script_text="", parser=None, opening=None,
        official_open=None, catalog=(), ledger=Ledger("task", {}), charge=_charge(),
        orig_gds=assets.entries["gds"].path, orig_gds_sha="", deck_sha="",
        installs=mismatched, policy=Policy(strategy="block_progress"),
        routes=BLOCK5_ROUTES, runtime=None, work_root=tmp_path,
    )
    with pytest.raises(ValueError, match="frozen"):
        BlockBackend(**kwargs)


def _official(
    positions: tuple[tuple[str, str, int], ...], raw: Path, raw_bytes: bytes
) -> OfficialReport:
    counts: dict[str, int] = {}
    for rule, _, multiplicity in positions:
        counts[rule] = counts.get(rule, 0) + multiplicity
    return OfficialReport(
        "OK",
        "",
        _CASE,
        tuple(sorted(counts)),
        MappingProxyType({rule: counts[rule] for rule in counts}),
        MappingProxyType(counts),
        sum(counts.values()),
        0,
        0,
        positions,
        (),
        sha256(raw_bytes).hexdigest(),
        str(raw),
    )


def _installed(phase: str) -> InstallCheck:
    return InstallCheck(
        "RSI-EDA",
        phase,
        True,
        (),
        MappingProxyType({}),
        MappingProxyType({}),
    )


def _formal_fixture(
    tmp_path: Path, *, sanity_charged: bool
) -> tuple[BlockParent, BlockCandidate, BlockContext]:
    assets = _bench(tmp_path / "bench")
    script = tmp_path / "candidate.py"
    script.write_bytes(b"candidate-script")
    gds = tmp_path / "candidate.gds"
    gds.write_bytes(b"candidate-gds")
    raw = tmp_path / "candidate.lyrpt"
    raw.write_bytes(b"<report-database/>")
    parent_raw = tmp_path / "parent.lyrpt"
    parent_raw.write_bytes(b"<report-database/>")
    script_sha = sha256(script.read_bytes()).hexdigest()
    gds_sha = sha256(gds.read_bytes()).hexdigest()
    raw_sha = sha256(raw.read_bytes()).hexdigest()
    parent_digest = "p" * 64
    candidate = BlockCandidate(
        "LOCKED", "", parent_digest, "1", str(script), script_sha, str(gds), gds_sha,
        (), None,
    )
    parent_report = _official((("M1.S.1", "T", 1),), parent_raw, parent_raw.read_bytes())
    parent = BlockParent(
        digest=parent_digest,
        gds_sha256=assets.entries["gds"].sha256 or "",
        script_sha256=assets.entries["layout_script"].sha256,
        verification_id="v-parent-001",
        report=parent_report,
    )
    official = _official((("M1.S.1", "K", 1),), raw, raw.read_bytes())
    ledger = Ledger("formal", {"drc": 1, "sanity": 1})

    def charge(resource: Literal["drc", "sanity"]) -> None:
        request = Charge(
            resource=resource,
            run_id="run-1",
            task_id="task-1",
            revision=1,
            attempt_id=1,
            event_id=(
                "task-1.r1.p" + "p" * 64 + ".sanity"
                if resource == "sanity"
                else "e-drc"
            ),
            purpose=resource,
            input_digest=gds_sha,
        )
        permit = reserve(ledger, request)
        permit.start(lambda timeout: None)
        permit.complete()

    charge("drc")
    if sanity_charged:
        charge("sanity")
    installs = _installed("before"), _installed("after")
    context = BlockContext(
        assets=assets,
        installs=installs,
        drc=BlockDrcEvidence(
            verification_id="v-cand-001",
            status="VERIFIED",
            gds_sha256=gds_sha,
            deck_sha256=assets.entries["deck"].sha256 or "",
            report_path=str(raw),
            report_sha256=raw_sha,
        ),
        official=official,
        sanity=SanityCheck(
            "PASSED",
            "",
            ("klayout", "-b"),
            0,
            None,
            None,
            None,
            None,
            MappingProxyType(
                {
                    "original_gds": assets.entries["gds"].sha256 or "",
                    "original_script": assets.entries["layout_script"].sha256 or "",
                    "candidate_gds": gds_sha,
                    "candidate_script": script_sha,
                }
            ),
            True,
            True,
            3,
            "",
        ),
        routes=RouteCheck(
            "PASSED", "partitions unchanged", (), (), (), "not_required", True,
            (19, 20, 21), (),
        ),
        policy=Policy(strategy="block_progress"),
        catalog=("M1.S.1",),
        ledger=ledger,
    )
    return parent, candidate, context


def test_formal_verification_without_sanity_accounting_is_unverified(
    tmp_path: Path,
) -> None:
    parent, candidate, context = _formal_fixture(tmp_path, sanity_charged=False)

    verification = formal_verification(parent, candidate, context, _charge())

    assert (verification.status, verification.reason) == (
        "UNVERIFIED",
        "missing sanity accounting",
    )


def test_formal_verification_with_the_booked_evidence_is_verified(tmp_path: Path) -> None:
    parent, candidate, context = _formal_fixture(tmp_path, sanity_charged=True)

    verification = formal_verification(parent, candidate, context, _charge())

    assert (verification.status, verification.hard_status) == ("VERIFIED", "PASSED")


def test_the_backend_refuses_to_verify_without_sanity_accounting(tmp_path: Path) -> None:
    ledger = Ledger("task", {"sanity": 0, "drc": 1})
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, ledger)
    result = backend.check(candidate)
    assert result.status == "UNVERIFIED" and "sanity budget" in result.reason
    assert ledger.balance("drc").reserved == ledger.balance("drc").charged == 0
    assert not tools.calls


def test_the_backend_takes_its_verification_from_d10(tmp_path: Path) -> None:
    ledger = Ledger("task", {"sanity": 1, "drc": 1})
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, ledger)
    result = backend.check(candidate)
    assert result.status == "VERIFIED" and result.hard_status == "PASSED"
    assert result.action_sha256 and result.parent_verification_id == "baseline"
    assert result.candidate_path and result.report_path
    assert result.candidate_digest == sha256(Path(result.candidate_path).read_bytes()).hexdigest()
    assert result.report_sha256 == sha256(Path(result.report_path).read_bytes()).hexdigest()
    assert tools.calls == ["render", "sanity", "drc"]
    assert backend.check(candidate) == result
    assert ledger.balance("drc").completed == ledger.balance("sanity").completed == 1


def test_a_sanity_that_runs_out_of_time_on_completion_is_not_accepted() -> None:
    now = [0.0]
    ledger = Ledger("task", {"sanity": 1}, seconds=1.0, clock=lambda: now[0])

    def call() -> SanityCheck:
        now[0] = 2.0
        return _sanity()

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: call),
    )

    assert outcome.check is None and "ran out" in outcome.problem
    assert [event.state for event in ledger.events] == [
        "reserved", "charged", "started", "failed"
    ]
    assert ledger.balance("sanity").failed == 1
    assert ledger.balance("sanity").completed == 0


def test_a_launch_check_that_raises_releases_the_reservation() -> None:
    ledger = Ledger("task", {"sanity": 1})
    launches: list[int] = []

    def call() -> SanityCheck:
        launches.append(1)
        return _sanity()

    def ready() -> str:
        raise RuntimeError("inputs vanished")

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=lambda start: start(lambda timeout: call), ready=ready,
    )

    assert outcome.check is None
    assert "not launched" in outcome.problem and "RuntimeError" in outcome.problem
    assert launches == []
    assert [event.state for event in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("sanity").reserved == 0


def test_another_candidates_sanity_cannot_pay_for_this_check(tmp_path: Path) -> None:
    parent, candidate, context = _formal_fixture(tmp_path, sanity_charged=False)
    booked_sanity(
        context.ledger, _charge(), event_id="other.sanity", input_digest="0" * 64,
        call=lambda start: start(lambda timeout: _sanity),
    )

    result = formal_verification(parent, candidate, context, _charge())

    assert result.status == "UNVERIFIED"
    assert "sanity accounting" in result.reason


_LAYOUT = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block5 = layout.create_cell("Block5")
cell_Block5.name = "Block5"
p893 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])
cell_Block5.shapes(layout.layer(pya.LayerInfo(30, 0))).insert(p893)
layout.write("Block5.gds")
"""


def _raw_report(item: str = "") -> str:
    return (
        "<report-database><categories><category><name>S.1</name></category>"
        f"</categories><items>{item}</items></report-database>"
    )


class LocalParser:
    """Only the external parser is substituted. D08 validates the raw XML."""

    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        values = ET.parse(path).findall("./items/item/values/value")
        return {"positions": [node.text for node in values]}

    def build_drc_json(
        self, parsed: dict[str, Any], case_name: str, design_type: str
    ) -> dict[str, Any]:
        positions = [{"key": key} for key in parsed["positions"]]
        return {"rules": {"S.1": {"violations": positions}} if positions else {}}

    def apply_dot_to_polygon_lookup(
        self, data: dict[str, Any], layout_script_path: str
    ) -> int:
        return 0

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        return 0

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        return str(violation["key"])


class LocalTools:
    """Controlled process boundary. Read back an actual, one-box GDS."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def render(self, script: Path, gds: Path) -> tuple[int, str]:
        self.calls.append("render")
        layout = db.Layout()
        layout.dbu = 0.00025
        cell = layout.create_cell("Block5")
        cell.shapes(layout.layer(30, 0)).insert(db.Box(4, 0, 24, 20))
        layout.write(str(gds))
        return 0, ""

    def start_sanity(
        self, command: tuple[str, ...], timeout: float | None
    ) -> Callable[[], ProcessResult]:
        return lambda: self.sanity(command)

    def sanity(self, command: tuple[str, ...]) -> ProcessResult:
        self.calls.append("sanity")
        output = Path(command[-1].split("=", 1)[1])
        output.write_text(json.dumps({
            "passed": True, "connectivity_preserved": True, "seeds_checked": 3,
        }))
        return ProcessResult(0, "ok")

    def start_drc(
        self, gds: Path, out_dir: Path, timeout: float | None
    ) -> Callable[[], tuple[Path, int]]:
        self.timeout = timeout
        return lambda: self.drc(gds, out_dir)

    def drc(self, gds: Path, out_dir: Path) -> tuple[Path, int]:
        self.calls.append("drc")
        out_dir.mkdir()
        path = out_dir / "report.lyrpt"
        path.write_text(_raw_report())
        return path, 0


def _block_case(
    tmp_path: Path, runtime: LocalTools, ledger: Ledger,
    *, routes: RouteRequirement = BLOCK5_ROUTES,
) -> tuple[BlockBackend, Candidate]:
    root = tmp_path / "bench"
    _bench(root).entries["layout_script"].path.write_text(_LAYOUT)
    assets = inventory(root, _CASE)
    index = parse_script(_LAYOUT)
    assert index.supported
    gds = assets.entries["gds"]
    deck = assets.entries["deck"].sha256
    assert deck and gds.sha256
    parent = Parent(gds.sha256, block_backend.block_objects(index, frozenset()))
    report_path = tmp_path / "opening.lyrpt"
    report_path.write_text(_raw_report(
        "<item><category>S.1</category><values><value>left</value></values></item>"
    ))
    parser = LocalParser()
    official = normalize_block(report_path, assets.entries["layout_script"].path, _CASE, parser)
    assert official.positions == (("S.1", "left", 1),)
    opening = Opening(
        parent=parent, report=block_backend.initial_report(official, "baseline"),
        rules=RuleBundle(deck, "v1", {"S.1": RuleEntry("spacing", "DBU")}),
    )
    expected = _installation(assets)
    backend = BlockBackend(
        assets=assets, index=index, script_text=_LAYOUT,
        parser=parser, opening=opening, official_open=official,
        catalog=("S.1",), ledger=ledger, charge=_charge(), orig_gds=gds.path,
        orig_gds_sha=gds.sha256, deck_sha=deck, policy=Policy(strategy="block_progress"),
        installs=install_checks(
            assets, expected, {"RSI-EDA:before": expected, "RSI-EDA:after": expected}
        ),
        routes=routes, runtime=runtime, work_root=tmp_path / "candidate",
    )
    moved = replace(parent.objects["p893"], bounds=Rect(4, 0, 24, 20))
    draft = Draft(parent.digest, "1", {"p893": moved})
    return backend, Candidate(parent, draft, preview(parent, draft, Limits(8, 8)))


def test_no_render_or_formal_call_without_sanity_budget(tmp_path: Path) -> None:
    ledger = Ledger("task", {"sanity": 0, "drc": 2})
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, ledger)
    assert "protection" not in backend.settles(candidate)
    assert backend.check(candidate).status == "UNVERIFIED"
    assert ledger.balance("sanity").charged == 0
    assert tools.calls == []


def test_sanity_timeout_after_launch_is_a_failure(tmp_path: Path) -> None:
    ledger = Ledger("task", {"sanity": 1, "drc": 1})

    class Timeout(LocalTools):
        def sanity(self, command: tuple[str, ...]) -> ProcessResult:
            self.calls.append("sanity")
            raise TimeoutError("tool launched but deadline expired")

    tools = Timeout()
    backend, candidate = _block_case(tmp_path, tools, ledger)
    assert "protection" not in backend.settles(candidate)
    assert backend.check(candidate).status == "UNVERIFIED"
    assert tools.calls == ["render", "sanity"]
    assert [e.state for e in ledger.events] == ["reserved", "charged", "started", "failed"]
    assert "deadline expired" in ledger.events[-1].reason


class OneEdit:
    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        raw = json.dumps({
            "program": "edit(id='p893', side='right', delta=4)\nverify()\n",
            "edit": {
                "target": "S.1@left", "checkpoint": "p893 starts at 0",
                "parameters": {"p893.delta": "registered action"},
                "expected": "move to x=4", "recheck": ["spacing"],
            },
            "submit": True,
        })
        return lambda: Answer(raw=raw)


def _exercise(backend: BlockBackend, ledger: Ledger) -> RepairTrace:
    session = Session(OneEdit(), "controlled")

    def actor(
        visible_input: str, budget: ApiBudget, *, phase: Phase = "act"
    ) -> RecordedDecision:
        return ask(session, visible_input, budget, phase=phase)

    opening = backend.opening()
    state = classify_task(
        SimpleNamespace(sha256=opening.parent.digest), opening.report,
        Assignment(experience="empty", strategy="block_progress"),
    )
    budget = RepairBudget(
        ledger=ledger, charge=_charge(), edits=True, view=Limits(8, 8),
        program=ProgramLimits(source_bytes=8192, nodes=2000, steps=2000, depth=16,
                              calls=32, values=400_000, seconds=60),
    )
    return diagnose(state, actor, backend, budget)


@pytest.mark.parametrize("timeout", [False, True])
def test_drc_failure_after_launch_is_charged_once(tmp_path: Path, timeout: bool) -> None:
    ledger = Ledger("task", {"sanity": 1, "drc": 1, "api": 1, "program": 1, "preview": 1},
                    seconds=60)

    class BrokenDrc(LocalTools):
        def drc(self, gds: Path, out_dir: Path) -> tuple[Path, int]:
            self.calls.append("drc")
            if timeout:
                raise TimeoutError("deadline")
            return out_dir / "missing.lyrpt", 3

    tools = BrokenDrc()
    backend, _ = _block_case(tmp_path, tools, ledger)
    trace = _exercise(backend, ledger)
    assert tools.calls == ["render", "sanity", "drc"]
    assert trace.outcome == "UNVERIFIED"
    assert [e.state for e in ledger.events if e.request.resource == "drc"] == [
        "reserved", "charged", "started", "failed",
    ]
    assert tools.timeout is not None and 0 < tools.timeout <= 60


def test_mismatched_task_ledger_is_rejected_before_edit(tmp_path: Path) -> None:
    backend_ledger = Ledger("different", {"sanity": 1})
    actor_ledger = Ledger("task", {"sanity": 1, "drc": 1, "api": 1, "program": 1, "preview": 1})
    tools = LocalTools()
    backend, _ = _block_case(tmp_path, tools, backend_ledger)
    with pytest.raises(ValueError, match="ledger"):
        _exercise(backend, actor_ledger)
    assert not tools.calls and not backend_ledger.events and not actor_ledger.events


def test_no_tool_call_on_unauthorized_or_diagonal_move(tmp_path: Path) -> None:
    tools = LocalTools()
    ledger = Ledger("task", {"sanity": 1, "drc": 1})
    backend, candidate = _block_case(tmp_path, tools, ledger)
    parent = candidate.parent
    moved = replace(parent.objects["p893"], bounds=Rect(4, 1, 24, 21))
    draft = Draft(parent.digest, "1", {"p893": moved})
    diagonal = Candidate(parent, draft, preview(parent, draft, Limits(8, 8)))
    assert "authorization" not in backend.settles(diagonal)
    assert not backend.check(diagonal).issued
    assert not tools.calls and not ledger.events


def test_backend_requires_both_routes_and_sanity_before_drc(tmp_path: Path) -> None:
    tools = LocalTools()
    ledger = Ledger("task", {"sanity": 1, "drc": 1})
    backend, candidate = _block_case(
        tmp_path, tools, ledger, routes=RouteRequirement(require_lvs=True),
    )
    assert "connectivity" not in backend.settles(candidate)
    assert backend.check(candidate).status == "UNVERIFIED"
    assert tools.calls == ["render", "sanity"]
    assert ledger.balance("drc").charged == 0


def test_missing_before_or_foreign_install_does_not_authorize_render() -> None:
    assert block_backend.install_problem((_installed("after"),))
    assert block_backend.install_problem((replace(_installed("before"), system="other"),))


def test_read_back_keeps_d10_identity_and_checks_fresh_bytes(tmp_path: Path) -> None:
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, Ledger("task", {"drc": 1, "sanity": 1}))
    verified = backend.check(candidate)
    read = backend.read_back(candidate, verified)
    assert read.report.verification_id == verified.verification_id
    with pytest.raises(RuntimeError):
        backend.read_back(candidate, replace(verified, verification_id="unrelated"))
    assert verified.candidate_path
    Path(verified.candidate_path).write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        backend.read_back(candidate, verified)
    assert backend.deliver(read.parent, read.report, tmp_path / "out").status == "INVALID"
    assert not (tmp_path / "out/final.gds").exists()


def test_bad_render_geometry_stops_before_sanity(tmp_path: Path) -> None:
    class WrongScale(LocalTools):
        def render(self, script: Path, gds: Path) -> tuple[int, str]:
            result = super().render(script, gds)
            layout = db.Layout()
            layout.read(str(gds))
            layout.dbu *= 2
            layout.write(str(gds))
            return result

    tools = WrongScale()
    backend, candidate = _block_case(tmp_path, tools, Ledger("task", {"drc": 1, "sanity": 1}))
    assert backend.check(candidate).status == "UNVERIFIED"
    assert tools.calls == ["render"]


def test_audit_preserves_both_hard_checks_and_formal_identity(tmp_path: Path) -> None:
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, Ledger("task", {"drc": 1, "sanity": 1}))
    result = backend.check(candidate)
    evidence, = backend.evidence()
    assert evidence.verification == result
    assert evidence.sanity and evidence.sanity.status == "PASSED"
    assert evidence.sanity.inputs["candidate_gds"] == result.candidate_digest
    assert evidence.routes and evidence.routes.commit_allowed
    assert evidence.official and evidence.official.raw_sha256 == result.report_sha256
    assert evidence.integrity and not evidence.failures
    assert tools.calls == ["render", "sanity", "drc"]


def test_foreign_parent_cannot_reuse_a_prepared_draft(tmp_path: Path) -> None:
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, Ledger("task", {"drc": 1, "sanity": 1}))
    assert backend.check(candidate).status == "VERIFIED"
    wrong = replace(candidate, parent=replace(candidate.parent, digest="b" * 64))
    assert backend.check(wrong).status == "UNVERIFIED"
    assert tools.calls == ["render", "sanity", "drc"]


def test_no_drc_capacity_skips_render_and_sanity(tmp_path: Path) -> None:
    tools = LocalTools()
    backend, candidate = _block_case(tmp_path, tools, Ledger("task", {"drc": 0, "sanity": 1}))
    assert backend.check(candidate).status == "UNVERIFIED"
    assert not tools.calls


def test_interrupted_preflight_releases_reservation_and_propagates() -> None:
    ledger = Ledger("task", {"sanity": 1})

    def interrupt() -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        booked_sanity(
            ledger, _charge(), event_id="interrupted", input_digest="a" * 64,
            call=lambda start: pytest.fail("unexpected launch"), ready=interrupt,
        )
    assert [e.state for e in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("sanity").reserved == 0


def test_incomplete_official_report_cannot_verify(tmp_path: Path) -> None:
    class MissingCategories(LocalTools):
        def drc(self, gds: Path, out_dir: Path) -> tuple[Path, int]:
            report, rc = super().drc(gds, out_dir)
            report.write_text("<report-database><items/></report-database>")
            return report, rc

    backend, candidate = _block_case(
        tmp_path, MissingCategories(), Ledger("task", {"drc": 1, "sanity": 1})
    )
    result = backend.check(candidate)
    assert result.status == "UNVERIFIED" and "categories" in result.reason


def test_failure_after_acceptance_names_current_parent_markers(tmp_path: Path) -> None:
    backend, candidate = _block_case(
        tmp_path, LocalTools(), Ledger("task", {"drc": 1, "sanity": 1})
    )
    accepted = backend.read_back(candidate, backend.check(candidate))
    assert accepted.report.markers == ()
    draft = Draft(accepted.parent.digest, "2", accepted.parent.objects)
    second = Candidate(accepted.parent, draft, preview(accepted.parent, draft, Limits(8, 8)))
    failure = backend.check(second)
    assert failure.status == "UNVERIFIED" and failure.parent_digest == accepted.parent.digest
    assert failure.parent_facts == ()


def test_foreign_drc_request_cannot_start_physical_check(tmp_path: Path) -> None:
    tools = LocalTools()
    ledger = Ledger("task", {"sanity": 1, "drc": 1})
    backend, candidate = _block_case(tmp_path, tools, ledger)
    assert backend.settles(candidate)
    request = replace(
        _charge(), resource="drc", purpose="formal", event_id="other.drc",
        input_digest="f" * 64,
    )
    with pytest.raises(ValueError, match="request"):
        backend.check_with_permit(candidate, reserve(ledger, request))
    assert tools.calls == ["render", "sanity"]
    assert ledger.balance("drc").charged == ledger.balance("drc").reserved == 0


@pytest.mark.parametrize("other_attempt", [False, True])
def test_identical_gds_does_not_transfer_sanity_across_drafts_or_attempts(
    tmp_path: Path, other_attempt: bool,
) -> None:
    parent, candidate, context = _formal_fixture(tmp_path, sanity_charged=False)
    assert candidate.gds_sha256
    booked_sanity(
        context.ledger, replace(_charge(), attempt_id=2 if other_attempt else 1),
        event_id=(
            "task-1.r1.p" + "p" * 64 + ".sanity"
            if other_attempt
            else "task-1.r2.p" + "p" * 64 + ".sanity"
        ),
        input_digest=candidate.gds_sha256,
        call=lambda start: start(lambda timeout: _sanity),
    )
    result = formal_verification(parent, candidate, context, _charge())
    assert result.status == "UNVERIFIED" and "sanity accounting" in result.reason


def test_expired_sanity_stops_before_partition_comparison(tmp_path: Path) -> None:
    now = 0.0

    class LateSanity(LocalTools):
        def sanity(self, command: tuple[str, ...]) -> ProcessResult:
            nonlocal now
            now = 5.0
            return super().sanity(command)

    ledger = Ledger("task", {"sanity": 1, "drc": 1}, seconds=5, clock=lambda: now)
    tools = LateSanity()
    backend, candidate = _block_case(tmp_path, tools, ledger)
    assert backend.check(candidate).status == "UNVERIFIED"
    assert ledger.balance("sanity").failed == 1 and tools.calls == ["render", "sanity"]
    assert backend.evidence()[0].routes is None


def test_cancelled_request_does_not_authorize_another_ledgers_permit(tmp_path: Path) -> None:
    tools = LocalTools()
    ledger = Ledger("task", {"sanity": 1, "drc": 1})
    backend, candidate = _block_case(tmp_path, tools, ledger)
    assert backend.settles(candidate)
    request = replace(
        _charge(), resource="drc", purpose="formal", event_id="task-1:1.drc",
        input_digest=draft_identity(candidate.draft),
    )
    reserve(ledger, request).cancel("unused")
    other = Ledger("other", {"drc": 1})
    with pytest.raises(ValueError, match="request"):
        backend.check_with_permit(candidate, reserve(other, request))
    assert tools.calls == ["render", "sanity"]
    assert other.balance("drc").charged == other.balance("drc").reserved == 0


class MovingTwice(LocalTools):
    def render(self, script: Path, gds: Path) -> tuple[int, str]:
        self.calls.append("render")
        layout = db.Layout()
        layout.dbu = 0.00025
        cell = layout.create_cell("Block5")
        x = 4 * self.calls.count("render")
        cell.shapes(layout.layer(30, 0)).insert(db.Box(x, 0, x + 20, 20))
        layout.write(str(gds))
        return 0, ""


def test_parent_revision(tmp_path: Path) -> None:
    tools = MovingTwice()
    backend, first = _block_case(
        tmp_path, tools, Ledger("task", {"drc": 2, "sanity": 2})
    )
    verification = backend.check(first)
    assert verification.status == "VERIFIED"
    parent = backend.read_back(first, verification).parent
    moved = replace(parent.objects["p893"], bounds=Rect(8, 0, 28, 20))
    draft = Draft(parent.digest, "1", {"p893": moved})
    again = Candidate(parent, draft, preview(parent, draft, Limits(8, 8)))
    second = backend.check(again)
    assert second.status == "VERIFIED", (second.reason, tools.calls)
    assert second.parent_verification_id == verification.verification_id
    events = [
        ev.request.event_id
        for ev in backend.ledger.events
        if ev.state == "completed"
    ]
    assert len(events) == len(set(events)) == 4


def test_diagnose_after_partial(tmp_path: Path) -> None:
    def item(key: str) -> str:
        return (
            "<item><category>S.1</category><values>"
            f"<value>{key}</value></values></item>"
        )

    class Improving(MovingTwice):
        def drc(self, gds: Path, out_dir: Path) -> tuple[Path, int]:
            path, status = super().drc(gds, out_dir)
            if self.calls.count("drc") == 1:
                path.write_text(_raw_report(item("left")))
            return path, status

    tools = Improving()
    ledger = Ledger("task", {"drc": 2, "sanity": 2, "preview": 2, "api": 2, "program": 2})
    b, _ = _block_case(tmp_path, tools, ledger)
    raw = tmp_path / "two.lyrpt"
    raw.write_text(_raw_report(item("left") + item("right")))
    official = normalize_block(
        raw, b.assets.entries["layout_script"].path, "Block5", b.parser
    )
    assert official.total == 2
    start = replace(b.opening(), report=block_backend.initial_report(official, "baseline"))
    backend = BlockBackend(
        assets=b.assets, index=b.index, script_text=b.script_text,
        parser=b.parser, opening=start, official_open=official,
        catalog=b.catalog, ledger=ledger, charge=b.charge, orig_gds=b.orig_gds,
        orig_gds_sha=b.orig_gds_sha, deck_sha=b.deck_sha, policy=b.policy,
        installs=b.installs, routes=BLOCK5_ROUTES, runtime=tools,
        work_root=b.work_root,
    )
    trace = _exercise(backend, ledger)
    assert trace.accepted == trace.formal_checks == 2
    assert trace.outcome == "COMPLETED"


def test_initial_report_markers_carry_bounds_and_rule_layer(tmp_path: Path) -> None:
    from rsi_eda.block.normalize import ViolationEntry

    raw = tmp_path / "raw.lyrpt"
    raw.write_text("x")
    digest = sha256(b"x").hexdigest()
    report = OfficialReport(
        "OK", "", _CASE, ("M1.S.2",), MappingProxyType({"M1.S.2": 1}),
        MappingProxyType({"M1.S.2": 1}), 1, 0, 0,
        (("M1.S.2", "key", 1),),
        (ViolationEntry("M1.S.2", "key", "edge_pair", (10, 20, 30, 40), 1),),
        digest, str(raw),
    )
    built = block_backend.initial_report(report, "vid", {"M1": (19, 0)})
    assert built.markers is not None
    marker = built.markers[0]
    assert (marker.rule, marker.key, marker.multiplicity) == ("M1.S.2", "key", 1)
    assert marker.bounds == Rect(10, 20, 30, 40)
    assert (marker.layer, marker.datatype) == (19, 0)
    plain = block_backend.initial_report(report, "vid")
    assert plain.markers is not None
    assert plain.markers[0].bounds == Rect(10, 20, 30, 40)
    assert plain.markers[0].layer is None and plain.markers[0].datatype is None


def test_initial_report_tolerates_a_degenerate_edge_bbox() -> None:
    from rsi_eda.block.normalize import ViolationEntry

    report = OfficialReport(
        "OK", "", _CASE, ("V2.M3.EN.2",), MappingProxyType({"V2.M3.EN.2": 1}),
        MappingProxyType({"V2.M3.EN.2": 1}), 1, 0, 0,
        (("V2.M3.EN.2", "edge", 1),),
        (ViolationEntry("V2.M3.EN.2", "edge", "edge", (3076, 3204, 3076, 3276), 1),),
        "0" * 64, "raw",
    )
    built = block_backend.initial_report(report, "vid", {"V2": (25, 0)})
    assert built.status == "VERIFIED" and built.markers is not None
    marker = built.markers[0]
    assert (marker.rule, marker.key, marker.multiplicity) == ("V2.M3.EN.2", "edge", 1)
    assert marker.bounds is None
    assert (marker.layer, marker.datatype) == (25, 0)
