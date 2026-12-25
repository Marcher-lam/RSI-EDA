"""R99: the real Block5 backend books its sanity and checks D10 evidence (offline).

No container is started here: the runtime is replaced or not reached, the
ledger is an in-memory M10 ledger, and the fixtures are temp files.
"""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, cast

import pytest

import rsi_eda.repair.block_backend as block_backend

from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.connectivity import RouteCheck
from rsi_eda.block.environment import InstallCheck, Installation
from rsi_eda.block.materialize import BlockCandidate
from rsi_eda.block.normalize import OfficialReport
from rsi_eda.block.sanity import SanityCheck
from rsi_eda.block.script import ScriptIndex
from rsi_eda.block.verify import BlockContext, BlockDrcEvidence, BlockParent, verify_block
from rsi_eda.gates.g2 import Policy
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
        call=lambda: check,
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
        call=call,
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
        call=lambda: _sanity("REJECTED", "connectivity broken"),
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

    def broke() -> SanityCheck:
        raise RuntimeError("docker missing")

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=broke,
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
        call=call, ready=lambda: "missing candidate inputs",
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
        image_tag="drc-benchmark-repair:latest",
        image_digest=digest,
        klayout_version=klayout,
        python_version="3.6.8",
        dependencies=(
            ("lxml", "4.2.3.0"),
            ("networkx", "2.5.1"),
            ("shapely", "1.8.5.post1"),
        ),
        benchmark_arg=str(assets.root),
        fixed_install=str(assets.root),
        fixed_deck_sha256=assets.entries["deck"].sha256 or "",
        read_only=True,
        network_disabled=True,
    )


def test_an_image_or_tool_identity_that_does_not_match_is_refused(tmp_path: Path) -> None:
    assets = _bench(tmp_path / "bench")
    expected = _installation(assets)
    same = {"H:before": expected, "H:after": expected}
    checks = install_checks(assets, expected, same)
    assert [check.valid for check in checks] == [True, True]
    assert install_problem(checks) == ""

    other_digest = replace(expected, image_digest="sha256:" + "0" * 64)
    mismatched = install_checks(
        assets, expected, {"H:before": other_digest, "H:after": expected}
    )
    problem = install_problem(mismatched)
    assert "mismatch.image_digest@before" in problem

    other_tool = replace(expected, klayout_version="0.30.2")
    tools = install_checks(
        assets, expected, {"H:before": expected, "H:after": other_tool}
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
        "H",
        phase,
        True,
        (),
        MappingProxyType({}),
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
            event_id=f"e-{resource}",
            purpose=resource,
            input_digest="a" * 64,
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

    verification = formal_verification(parent, candidate, context)

    assert (verification.status, verification.reason) == (
        "UNVERIFIED",
        "missing sanity accounting",
    )


def test_formal_verification_with_the_booked_evidence_is_verified(tmp_path: Path) -> None:
    parent, candidate, context = _formal_fixture(tmp_path, sanity_charged=True)

    verification = formal_verification(parent, candidate, context)

    assert (verification.status, verification.hard_status) == ("VERIFIED", "PASSED")


def test_the_backend_refuses_to_verify_without_sanity_accounting(tmp_path: Path) -> None:
    parent, _candidate, context = _formal_fixture(tmp_path, sanity_charged=True)
    backend = cast(Any, object.__new__(BlockBackend))
    backend.parent_facts = ()
    backend._parents = {parent.digest: SimpleNamespace(block_parent=parent)}
    script = Path(context.official.raw_path).with_name("candidate.py")
    gds = Path(context.drc.report_path).with_name("candidate.gds")
    prepared = block_backend._Prepared(
        script_path=script,
        gds_path=gds,
        integrity=True,
        sanity=None,
        sanity_problem="sanity was not booked: quota zero",
    )
    candidate = SimpleNamespace(
        draft=SimpleNamespace(revision="1"),
        parent=SimpleNamespace(digest=parent.digest),
    )

    verification = backend._formal(candidate, prepared)

    assert (verification.status, verification.reason) == (
        "UNVERIFIED",
        "missing sanity accounting: sanity was not booked: quota zero",
    )


def test_the_backend_takes_its_verification_from_d10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, _candidate, context = _formal_fixture(tmp_path, sanity_charged=True)
    script = Path(context.official.raw_path).with_name("candidate.py")
    gds = Path(context.drc.report_path).with_name("candidate.gds")
    backend = cast(Any, object.__new__(BlockBackend))
    backend.parent_facts = ()
    backend.runtime = SimpleNamespace(
        drc=lambda _gds, _out: (Path(context.official.raw_path), 0)
    )
    backend._normalizer = lambda _raw, _script, _case: context.official
    backend.assets = context.assets
    backend.installs = context.installs
    backend.deck_sha = context.drc.deck_sha256
    backend.policy = context.policy
    backend.catalog = context.catalog
    backend.ledger = context.ledger
    backend._parents = {parent.digest: SimpleNamespace(block_parent=parent)}
    backend.routes_requirement = BLOCK5_ROUTES
    backend._prefix = "t"
    prepared = block_backend._Prepared(
        script_path=script,
        gds_path=gds,
        script_sha=sha256(script.read_bytes()).hexdigest(),
        gds_sha=context.drc.gds_sha256,
        integrity=True,
        sanity=context.sanity,
        routes=context.routes,
    )
    called: list[int] = []
    real = verify_block

    def spy(p: Any, c: Any, ctx: Any) -> Any:
        called.append(1)
        return real(p, c, ctx)

    monkeypatch.setattr("rsi_eda.repair.block_backend.verify_block", spy)
    candidate = SimpleNamespace(
        draft=SimpleNamespace(revision="1"),
        parent=SimpleNamespace(digest=parent.digest),
    )

    verification = backend._formal(candidate, prepared)

    assert called == [1]
    assert verification.status == "VERIFIED"


def test_a_sanity_that_runs_out_of_time_on_completion_is_not_accepted() -> None:
    now = [0.0]
    ledger = Ledger("task", {"sanity": 1}, seconds=1.0, clock=lambda: now[0])

    def call() -> SanityCheck:
        now[0] = 2.0
        return _sanity()

    outcome = booked_sanity(
        ledger, _charge(), event_id="task-1:1.sanity", input_digest="a" * 64,
        call=call,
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
        call=call, ready=ready,
    )

    assert outcome.check is None
    assert "not launched" in outcome.problem and "RuntimeError" in outcome.problem
    assert launches == []
    assert [event.state for event in ledger.events] == ["reserved", "cancelled"]
    assert ledger.balance("sanity").reserved == 0
