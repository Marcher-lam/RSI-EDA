"""D10: bind one Block candidate's formal evidence for the shared G2 gate."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from rsi_eda.block.assets import inventory
from rsi_eda.block.connectivity import RouteCheck
from rsi_eda.block.environment import InstallCheck
from rsi_eda.block.materialize import BlockCandidate
from rsi_eda.block.normalize import OfficialReport
from rsi_eda.block.sanity import SanityCheck
from rsi_eda.block.verify import (
    BlockContext,
    BlockDrcEvidence,
    BlockParent,
    BlockVerification,
    verify_block,
)
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.budget import Charge, Ledger, reserve

_CASE = "Block2"


def _bench(root: Path) -> Path:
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
    return root


def _report(
    positions: tuple[tuple[str, str, int], ...], raw_path: Path, raw_bytes: bytes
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
        str(raw_path),
    )


def _installed(system: str, phase: str) -> InstallCheck:
    return InstallCheck(
        system,
        phase,
        True,
        (),
        MappingProxyType({"klayout": "0.30.1", "python": "3.6.8"}),
        MappingProxyType({}),
    )


def _charge(ledger: Ledger, resource: Literal["drc", "sanity"]) -> None:
    request = Charge(
        resource=resource,
        run_id="run",
        task_id="task",
        revision=1,
        attempt_id=1,
        event_id=f"e-{resource}",
        purpose=resource,
        input_digest="a" * 64,
    )
    permit = reserve(ledger, request)
    permit.start(lambda timeout: None)
    permit.complete()


def _context(
    tmp_path: Path,
    positions: tuple[tuple[str, str, int], ...],
    *,
    verification_id: str = "v-cand-001",
) -> tuple[BlockContext, Path, Path, Path, BlockCandidate]:
    assets = inventory(_bench(tmp_path / "bench"), _CASE)
    script = tmp_path / "candidate.py"
    script.write_bytes(b"candidate-script")
    gds = tmp_path / "candidate.gds"
    gds.write_bytes(b"candidate-gds")
    raw = tmp_path / "candidate.lyrpt"
    raw.write_bytes(b"<report-database/>")
    script_sha = sha256(script.read_bytes()).hexdigest()
    gds_sha = sha256(gds.read_bytes()).hexdigest()
    raw_sha = sha256(raw.read_bytes()).hexdigest()
    deck_sha = assets.entries["deck"].sha256
    assert deck_sha is not None
    candidate = BlockCandidate(
        "LOCKED",
        "",
        "p" * 64,
        "r2",
        str(script),
        script_sha,
        str(gds),
        gds_sha,
        (),
        None,
    )
    official = _report(positions, raw, raw.read_bytes())
    ledger = Ledger("verify", {"drc": 1, "sanity": 1})
    _charge(ledger, "drc")
    _charge(ledger, "sanity")
    context = BlockContext(
        assets=assets,
        installs=(_installed("RSI-EDA", "before"), _installed("RSI-EDA", "after")),
        drc=BlockDrcEvidence(
            verification_id=verification_id,
            status="VERIFIED",
            gds_sha256=gds_sha,
            deck_sha256=deck_sha,
            report_path=str(raw),
            report_sha256=raw_sha,
        ),
        official=official,
        sanity=SanityCheck(
            "PASSED",
            "",
            (),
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
            "PASSED",
            "partitions unchanged",
            (),
            (),
            (),
            "declared",
            True,
            (19, 20, 21),
            (),
        ),
        policy=Policy(strategy="target_strict", targets=(Location("M1.S.1", "T"),)),
        catalog=("M1.S.1", "M4.AUX.1"),
        ledger=ledger,
    )
    return context, script, gds, raw, candidate


def test_dac_verified_binding(tmp_path: Path) -> None:
    context, script, gds, raw, candidate = _context(tmp_path, ())
    parent_bytes = b"parent-gds"
    parent_path = tmp_path / "parent.lyrpt"
    parent_path.write_bytes(b"parent-raw")
    parent_report = _report(
        (("M1.S.1", "T", 1),), parent_path, b"parent-raw"
    )
    parent = BlockParent(
        sha256(parent_bytes).hexdigest(),
        sha256(parent_bytes).hexdigest(),
        "s" * 64,
        "v-parent",
        parent_report,
    )
    candidate = BlockCandidate(
        candidate.status,
        candidate.reason,
        parent.digest,
        candidate.revision,
        candidate.script_path,
        candidate.script_sha256,
        candidate.gds_path,
        candidate.gds_sha256,
        candidate.differences,
        candidate.readback,
    )

    result = verify_block(parent, candidate, context)

    assert isinstance(result, BlockVerification)
    assert result.status == "VERIFIED"
    assert result.reason == ""
    assert result.verification_id == "v-cand-001"
    assert result.parent_digest == parent.digest
    assert result.candidate_digest == candidate.gds_sha256
    record = result.verification
    assert isinstance(record, Verification)
    assert record.status == "VERIFIED"
    assert record.issued
    assert record.verification_id == "v-cand-001"
    assert record.parent_digest == parent.digest
    assert record.candidate_digest == candidate.gds_sha256
    assert record.candidate_path == str(gds)
    assert record.report_path == str(raw)
    assert record.report_sha256 == sha256(raw.read_bytes()).hexdigest()
    assert record.deck_sha256 == context.assets.entries["deck"].sha256
    assert record.parent_verification_id == "v-parent"
    assert record.parent_gds_sha256 == parent.gds_sha256
    assert record.catalog == ("M1.S.1", "M4.AUX.1")
    assert record.hard_status == "PASSED"
    items = {name: status for name, status, _ in record.hard_items or ()}
    assert set(items) == {
        "objects",
        "authorization",
        "protection",
        "reachability",
        "partitions",
        "no_shorts",
    }
    assert all(status == "PASSED" for status in items.values())
    assert record.candidate_facts is not None and record.candidate_facts == ()
    assert record.parent_facts is not None and len(record.parent_facts) == 1
    assert result.verdict.decision == "ADVANCE"
    assert result.verdict.reason == "target_removed"
    assert result.verdict.task_complete is True
    assert judge(record, context.policy) == result.verdict
    costs = {entry.resource: entry for entry in result.costs}
    assert set(costs) == {"drc", "sanity"}
    assert costs["drc"].charged == 1 and costs["drc"].completed == 1
    assert costs["sanity"].charged == 1 and costs["sanity"].completed == 1

    # A valid flag cannot make another installation evidence for RSI-EDA.
    for installs in (
        (_installed("other", "before"), _installed("RSI-EDA", "after")),
        (_installed("RSI-EDA", "after"),),
    ):
        invalid = verify_block(parent, candidate, replace(context, installs=installs))
        assert invalid.status == "INVALID"
        assert "install" in invalid.reason

    # The parent report bytes and status must still be trustworthy.
    parent_path.write_bytes(b"changed-parent")
    parent_changed = verify_block(parent, candidate, context)
    assert parent_changed.status == "INVALID"
    assert "parent report changed" in parent_changed.reason
    assert parent_changed.verdict.decision == "INVALID"

    broken_parent = replace(
        parent,
        report=replace(parent_report, status="INVALID", reason="invalid input"),
    )
    parent_unverified = verify_block(broken_parent, candidate, context)
    assert parent_unverified.status == "UNVERIFIED"
    assert "parent report" in parent_unverified.reason
    assert parent_unverified.verdict.decision == "UNVERIFIED"

    # Inputs must still match after the check; tampering invalidates the binding.
    parent_path.write_bytes(b"parent-raw")
    gds.write_bytes(b"changed-after-check")
    tampered = verify_block(parent, candidate, context)
    assert tampered.status == "INVALID"
    assert "candidate GDS changed" in tampered.reason
    assert script.exists()


def test_dac_remote_addition(tmp_path: Path) -> None:
    context, script, gds, raw, candidate = _context(
        tmp_path,
        (("M1.S.1", "D", 1), ("M1.S.1", "R", 1)),
    )
    parent_raw_path = tmp_path / "parent.lyrpt"
    parent_raw_path.write_bytes(b"parent-raw")
    parent_report = _report(
        (
            ("M1.S.1", "T", 1),
            ("M1.S.1", "D", 1),
            ("M1.S.1", "E", 1),
        ),
        parent_raw_path,
        b"parent-raw",
    )
    parent_bytes = b"parent-gds"
    parent = BlockParent(
        sha256(parent_bytes).hexdigest(),
        sha256(parent_bytes).hexdigest(),
        "s" * 64,
        "v-parent",
        parent_report,
    )
    candidate = replace(candidate, parent_digest=parent.digest)
    context = replace(
        context,
        policy=Policy(strategy="block_progress"),
    )
    before = (parent.digest, parent.report.positions)

    result = verify_block(parent, candidate, context)

    assert result.status == "VERIFIED"
    assert result.verdict.decision == "REJECTED"
    assert result.verdict.reason == "new_location"
    assert result.verdict.added == 1
    assert result.verdict.retained == 1
    assert result.verdict.delta is not None
    assert len(result.verdict.delta.added) == 1
    assert result.verification.hard_status == "PASSED"
    assert result.verification.candidate_facts is not None
    assert result.verification.parent_facts is not None
    assert len(result.verification.candidate_facts) == 2
    assert len(result.verification.parent_facts) == 3
    assert (
        sum(item.multiplicity for item in result.verification.candidate_facts)
        < sum(item.multiplicity for item in result.verification.parent_facts)
    )
    assert judge(result.verification, context.policy) == result.verdict
    # The parent record is retained untouched.
    assert (parent.digest, parent.report.positions) == before
    assert result.parent_digest == parent.digest
    assert script.exists() and gds.exists() and raw.exists()
