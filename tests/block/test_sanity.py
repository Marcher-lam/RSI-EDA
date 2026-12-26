"""D09: run the frozen official sanity check and separate gaps from violations."""

from hashlib import sha256
from pathlib import Path

from rsi_eda.block.assets import inventory
from rsi_eda.block.sanity import (
    ProcessResult,
    SanityCandidate,
    SanityCheck,
    run_sanity,
)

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


def _candidate(tmp_path: Path) -> SanityCandidate:
    script = tmp_path / "candidate.py"
    script.write_text("script")
    gds = tmp_path / "candidate.gds"
    gds.write_bytes(b"candidate-gds")
    return SanityCandidate(script, gds)


def _json_out(command: tuple[str, ...]) -> Path:
    for item in command:
        if item.startswith("sanity_json_out="):
            return Path(item.split("=", 1)[1])
    raise AssertionError("sanity_json_out missing from command")


def test_dac_sanity_pass(tmp_path: Path) -> None:
    assets = inventory(_bench(tmp_path / "bench"), _CASE)
    candidate = _candidate(tmp_path)
    seen: list[tuple[str, ...]] = []

    def runner(command: tuple[str, ...]) -> ProcessResult:
        seen.append(command)
        _json_out(command).write_text(
            '{"passed": true, "connectivity_preserved": true, '
            '"seeds_checked": 189, "details": "All 189 seeds verified."}'
        )
        return ProcessResult(0, "sanity log output\n")

    out = tmp_path / "out"
    check = run_sanity(assets, candidate, out, run=runner)

    assert isinstance(check, SanityCheck)
    assert check.status == "PASSED"
    assert check.passed is True
    assert check.connectivity_preserved is True
    assert check.seeds_checked == 189
    assert check.exit_code == 0
    assert len(seen) == 1
    command = seen[0]
    assert str(assets.entries["sanity_check"].path) in command
    assert f"original_gds_path={assets.entries['gds'].path}" in command
    assert f"original_script_path={assets.entries['layout_script'].path}" in command
    assert "modified_gds_path=" + str(candidate.gds_path) in command
    assert "modified_script_path=" + str(candidate.script_path) in command
    assert "design_type=block" in command
    assert check.json_path == str(out / "sanity.json")
    assert check.json_sha256 == sha256((out / "sanity.json").read_bytes()).hexdigest()
    assert check.log_path == str(out / "sanity.log")
    assert check.log_sha256 == sha256((out / "sanity.log").read_bytes()).hexdigest()
    assert check.inputs["original_gds"] == assets.entries["gds"].sha256
    assert check.inputs["candidate_gds"] == sha256(b"candidate-gds").hexdigest()
    assert check.details == "All 189 seeds verified."


def test_dac_sanity_gap(tmp_path: Path) -> None:
    assets = inventory(_bench(tmp_path / "bench"), _CASE)
    candidate = _candidate(tmp_path)

    def run_with(payload: str | None, exit_code: int, name: str) -> SanityCheck:
        def runner(command: tuple[str, ...]) -> ProcessResult:
            if payload is not None:
                _json_out(command).write_text(payload)
            return ProcessResult(exit_code, "log\n")

        return run_sanity(assets, candidate, tmp_path / name, run=runner)

    no_seeds = run_with(
        '{"passed": true, "connectivity_preserved": true}', 0, "no-seeds"
    )
    assert no_seeds.status == "UNVERIFIED"
    assert "seeds_checked" in no_seeds.reason
    assert no_seeds.seeds_checked is None

    unreadable = run_with("not-json", 0, "unreadable")
    assert unreadable.status == "UNVERIFIED"
    assert "json" in unreadable.reason.lower()
    assert unreadable.json_path is not None

    missing_json = run_with(None, 0, "missing-json")
    assert missing_json.status == "UNVERIFIED"
    assert "json" in missing_json.reason.lower()

    def runner_binary(command: tuple[str, ...]) -> ProcessResult:
        _json_out(command).write_bytes(b"\xff\xab\xba")
        return ProcessResult(0, "log\n")

    binary = run_sanity(assets, candidate, tmp_path / "binary", run=runner_binary)
    assert binary.status == "UNVERIFIED"
    assert "json" in binary.reason.lower()
    assert binary.json_path is not None

    abnormal = run_with(
        '{"passed": true, "connectivity_preserved": true, "seeds_checked": 10}',
        2,
        "abnormal",
    )
    assert abnormal.status == "UNVERIFIED"
    assert "exit" in abnormal.reason

    disconnected = run_with(
        '{"passed": false, "connectivity_preserved": false, '
        '"seeds_checked": 189, "details": "FAILED: 1 seed missing"}',
        1,
        "disconnected",
    )
    assert disconnected.status == "REJECTED"
    assert "connectivity" in disconnected.reason
    assert disconnected.passed is False
    assert disconnected.connectivity_preserved is False
    assert disconnected.seeds_checked == 189
