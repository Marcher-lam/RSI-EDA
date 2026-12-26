"""D15: isolated official scoring and independent re-scoring."""

import json
from hashlib import sha256
from pathlib import Path

from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.handoff import BindingBundle, SealedHandoff, seal_handoff
from rsi_eda.block.run_files import RunFiles, open_run
from rsi_eda.block.scoring import ScoreAudit, ScoreProcess, score_handoff

_CASE = "Block2"


def _bench(root: Path) -> Path:
    content = {
        "testcase/asap7/asap7.lydrc": b"deck-bytes",
        f"testcase/asap7/block/layout_script/{_CASE}.py": b"original-script",
        f"testcase/asap7/block/gds/{_CASE}.gds": b"original-gds",
        f"testcase/asap7/block/drc_report/{_CASE}.drc.json": b'{"rules": {}, "total": 1}',
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _sealed(tmp: Path) -> tuple[AssetSet, RunFiles, SealedHandoff, BindingBundle]:
    assets = inventory(_bench(tmp / "bench"), _CASE)
    files = open_run(tmp / "out", {"case": _CASE, "view": "v1"}, lambda: 10.0)
    files.finish(agent_status="success", tokens={"input_tokens": 2})
    gds = tmp / "sealed.gds"
    gds.write_bytes(b"final-gds-v1")
    report = tmp / "sealed.drc.json"
    report.write_bytes(b'{"rules": {}}')
    script = tmp / "sealed.py"
    script.write_bytes(b"candidate-script")
    raw = tmp / "sealed.raw"
    raw.write_bytes(b"raw-report")
    bundle = BindingBundle(
        verification_id="v1",
        gds_path=gds,
        gds_sha256=sha256(gds.read_bytes()).hexdigest(),
        official_report_path=report,
        official_report_sha256=sha256(report.read_bytes()).hexdigest(),
        script_sha256=sha256(script.read_bytes()).hexdigest(),
        deck_sha256="2" * 64,
        parser_sha256="3" * 64,
        raw_report_sha256=sha256(raw.read_bytes()).hexdigest(),
        parent_digest="p0",
        script_path=script,
        raw_report_path=raw,
    )
    state = files.case_dir / "layout-state.json"
    state.write_text(
        json.dumps(
            {
                "events": [
                    {"event_id": "e1", "decision": "ACCEPTED", "verification_id": "v1"}
                ],
                "baseline": None,
            }
        )
    )
    sealed = seal_handoff(files, state, {"v1": bundle})
    assert sealed.status == "SEALED"
    return assets, files, sealed, bundle


def _runner(calls: list[tuple[str, ...]]) -> object:
    def run(command: tuple[str, ...]) -> ScoreProcess:
        calls.append(command)
        out = Path(command[command.index("--output") + 1])
        original = Path(command[command.index("--original-drc") + 1])
        new = Path(command[command.index("--new-drc") + 1])
        meta = Path(command[command.index("--agent-meta") + 1])
        payload = {
            "repair_rate": 1.0,
            "new_violation_rate": 0.0,
            "original_violations": int(json.loads(original.read_text())["total"]),
            "final_violations": 0,
            "removed_violations": 1,
            "new_violations": 0,
            "valid_repair": True,
            "agent_status": json.loads(meta.read_text())["agent_status"],
            "input_digest": sha256(
                original.read_bytes() + new.read_bytes() + meta.read_bytes()
            ).hexdigest(),
        }
        out.write_text(json.dumps(payload, sort_keys=True, indent=2))
        return ScoreProcess(0, "scored\n")

    return run


def test_dac_score_replay(tmp_path: Path) -> None:
    assets, files, sealed, bundle = _sealed(tmp_path)
    calls: list[tuple[str, ...]] = []
    first_dest = tmp_path / "audit-1"

    first = score_handoff(assets, sealed, first_dest, run=_runner(calls))  # type: ignore[arg-type]

    assert isinstance(first, ScoreAudit)
    assert first.status == "SCORED"
    assert first.reason == ""
    assert first.exit_code == 0
    assert len(calls) == 1
    command = calls[0]
    assert str(assets.entries["score_repair"].path) in command
    assert "--original-drc" in command
    assert str(assets.entries["drc_report"].path) in command
    assert "--new-drc" in command
    assert str(files.root / "final.drc.json") in command
    assert "--agent-meta" in command
    assert str(files.agent_meta_path) in command
    assert "--output" in command
    first_output = first_dest / "official_score.json"
    assert first.official_score_path == str(first_output)
    assert first.official_score_sha256 == sha256(first_output.read_bytes()).hexdigest()
    assert first.official_score is not None
    assert first.official_score["repair_rate"] == 1.0
    assert first.official_score["original_violations"] == 1
    assert first.inputs["original_drc"] == assets.entries["drc_report"].sha256
    assert first.inputs["new_drc"] == bundle.official_report_sha256
    assert first.inputs["agent_meta"] == sha256(
        files.agent_meta_path.read_bytes()
    ).hexdigest()
    assert first.inputs["score_script"] == assets.entries["score_repair"].sha256
    assert first.audit_path == str(first_dest / "score_audit.json")
    assert Path(first.audit_path).is_file()
    assert first.result_path == str(files.root / "result.json")
    result = json.loads((files.root / "result.json").read_text())
    assert result["run_valid"] is True
    assert result["score_ref"] == {
        "path": str(first_output),
        "sha256": first.official_score_sha256,
    }
    assert result["first_last_delta"] == {
        "original_violations": 1,
        "final_violations": 0,
        "removed_violations": 1,
        "new_violations": 0,
    }
    assert result["costs"]["scoring_calls"] == 1
    assert result["costs"]["agent_runtime_seconds"] == 0.0
    assert result["acceptance"]["agent_status"] == "success"
    assert result["acceptance"]["valid_repair"] is True
    assert result["anomalies"] == []

    original_score_bytes = first_output.read_bytes()
    original_result_bytes = (files.root / "result.json").read_bytes()

    second_dest = tmp_path / "audit-2"
    second = score_handoff(assets, sealed, second_dest, run=_runner(calls))  # type: ignore[arg-type]

    assert second.status == "SCORED"
    assert len(calls) == 2
    assert second.official_score == first.official_score
    assert second.official_score_path == str(second_dest / "official_score.json")
    assert second.audit_path == str(second_dest / "score_audit.json")
    assert Path(second.audit_path).is_file()
    assert first_output.read_bytes() == original_score_bytes
    assert (files.root / "result.json").read_bytes() == original_result_bytes
    second_result = json.loads((second_dest / "result.json").read_text())
    assert second_result["score_ref"] == {
        "path": str(first_output),
        "sha256": sha256(original_score_bytes).hexdigest(),
    }
    assert second_result["audit_score_ref"] == {
        "path": second.official_score_path,
        "sha256": second.official_score_sha256,
    }


def test_dac_score_tamper(tmp_path: Path) -> None:
    targets = ("final_gds", "final_drc", "script", "agent_meta")
    for name in targets:
        case_dir = tmp_path / name
        case_dir.mkdir()
        assets, files, sealed, bundle = _sealed(case_dir)
        calls: list[tuple[str, ...]] = []

        def run(command: tuple[str, ...]) -> ScoreProcess:
            calls.append(command)
            return ScoreProcess(0, "")

        if name == "final_gds":
            (files.case_dir / "final.gds").write_bytes(b"tampered-gds")
        elif name == "final_drc":
            (files.root / "final.drc.json").write_bytes(b'{"rules": {"x": 1}}')
        elif name == "script":
            assert bundle.script_path is not None
            bundle.script_path.write_bytes(b"tampered-script")
        else:
            files.agent_meta_path.write_text(
                json.dumps({"agent_status": "success", "agent_runtime_seconds": 999})
            )

        dest = case_dir / "audit"
        audit = score_handoff(assets, sealed, dest, run=run)

        assert audit.status == "INVALID", name
        assert name in audit.changes, (name, audit.changes)
        assert name in audit.reason
        assert calls == []
        assert not (dest / "official_score.json").exists()
        assert audit.official_score_path is None
        result_path = files.root / "result.json"
        assert result_path.is_file()
        result = json.loads(result_path.read_text())
        assert result["run_valid"] is False
        assert result["invalid_stage"] == "verify_seal"
        assert result["costs"]["scoring_calls"] == 0
        assert "agent_runtime_seconds" in result["costs"]
        assert result["anomalies"]
        assert json.loads((dest / "result.json").read_text()) == result


def test_dac_original_report_rechecked(tmp_path: Path) -> None:
    case_dir = tmp_path / "official"
    case_dir.mkdir()
    assets, files, sealed, _ = _sealed(case_dir)
    calls: list[tuple[str, ...]] = []
    first = score_handoff(assets, sealed, case_dir / "audit-1", run=_runner(calls))  # type: ignore[arg-type]
    assert first.status == "SCORED" and len(calls) == 1

    original_report = assets.entries["drc_report"].path
    original_report.write_text('{"rules": {"x": 1}, "total": 99}')

    second = score_handoff(assets, sealed, case_dir / "audit-2", run=_runner(calls))  # type: ignore[arg-type]

    assert second.status == "INVALID"
    assert "drc_report" in second.changes
    assert "official" in second.reason and "drc_report" in second.reason
    assert len(calls) == 1
    assert second.official_score_path is None
    assert not (case_dir / "audit-2" / "official_score.json").exists()
