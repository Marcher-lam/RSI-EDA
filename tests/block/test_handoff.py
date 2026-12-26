"""D14: seal the unique delivery for the last accepted event or baseline."""

import json
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from rsi_eda.block.handoff import (
    BindingBundle,
    SealedHandoff,
    seal_handoff,
)
from rsi_eda.block.run_files import RunFiles, open_run


def _files(tmp: Path) -> RunFiles:
    files = open_run(tmp / "out", {"case": "Block2", "view": "v1"}, lambda: 42.0)
    files.finish(agent_status="success", tokens={"input_tokens": 1})
    return files


def _bundle(
    tmp: Path,
    name: str,
    *,
    verification_id: str,
    gds: bytes,
    report: bytes,
    parent: str = "p0",
) -> BindingBundle:
    gds_path = tmp / f"{name}.gds"
    gds_path.write_bytes(gds)
    report_path = tmp / f"{name}.drc.json"
    report_path.write_bytes(report)
    script_path = tmp / f"{name}.py"
    script_path.write_bytes(f"script-{name}".encode())
    raw_path = tmp / f"{name}.raw"
    raw_path.write_bytes(f"raw-{name}".encode())
    return BindingBundle(
        verification_id=verification_id,
        gds_path=gds_path,
        gds_sha256=sha256(gds).hexdigest(),
        official_report_path=report_path,
        official_report_sha256=sha256(report).hexdigest(),
        script_sha256=sha256(script_path.read_bytes()).hexdigest(),
        deck_sha256="2" * 64,
        parser_sha256="3" * 64,
        raw_report_sha256=sha256(raw_path.read_bytes()).hexdigest(),
        sanity_json_sha256="5" * 64,
        sanity_log_sha256="6" * 64,
        scoring_inputs=(("original_drc", "7" * 64),),
        parent_digest=parent,
        script_path=script_path,
        raw_report_path=raw_path,
    )


def _state(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload))
    return path


def test_dac_latest_accepted(tmp_path: Path) -> None:
    files = _files(tmp_path)
    v1 = _bundle(
        tmp_path,
        "v1",
        verification_id="v1",
        gds=b"accepted-gds-v1",
        report=b'{"rules": {}}',
        parent="p0",
    )
    v2 = _bundle(
        tmp_path,
        "v2",
        verification_id="v2",
        gds=b"rejected-gds-v2",
        report=b'{"rules": {"x": 1}}',
    )
    # Preview/verification directory numbers do not influence selection.
    files.preview_dir(9)
    files.drc_dir(3)
    state = _state(
        files.case_dir / "layout-state.json",
        {
            "events": [
                {
                    "event_id": "e1",
                    "decision": "ACCEPTED",
                    "verification_id": "v1",
                    "parent_before": "p0",
                    "parent_after": v1.gds_sha256,
                },
                {
                    "event_id": "e2",
                    "decision": "REJECTED",
                    "verification_id": "v2",
                    "parent_before": v1.gds_sha256,
                    "parent_after": v1.gds_sha256,
                },
            ],
            "baseline": None,
        },
    )
    bindings = MappingProxyType({"v1": v1, "v2": v2})

    sealed = seal_handoff(files, state, bindings)

    assert isinstance(sealed, SealedHandoff)
    assert sealed.status == "SEALED"
    assert sealed.reason == ""
    assert sealed.verification_id == "v1"
    assert sealed.accepted_event_id == "e1"
    assert sealed.parent_digest == "p0"
    assert sealed.baseline is False
    final_gds = files.case_dir / "final.gds"
    final_drc = files.root / "final.drc.json"
    handoff = files.case_dir / "handoff.json"
    assert sealed.final_gds_path == str(final_gds)
    assert sealed.final_gds_sha256 == sha256(b"accepted-gds-v1").hexdigest()
    assert final_gds.read_bytes() == b"accepted-gds-v1"
    assert sealed.final_drc_path == str(final_drc)
    assert sealed.final_drc_sha256 == sha256(b'{"rules": {}}').hexdigest()
    assert final_drc.read_bytes() == b'{"rules": {}}'
    assert sealed.handoff_path == str(handoff)
    assert sealed.handoff_sha256 == sha256(handoff.read_bytes()).hexdigest()
    payload = json.loads(handoff.read_text())
    assert payload["verification_id"] == "v1"
    assert payload["event_id"] == "e1"
    assert payload["parent_digest"] == "p0"
    assert payload["final_gds_sha256"] == v1.gds_sha256
    assert payload["final_drc_sha256"] == v1.official_report_sha256
    deps = payload["dependencies"]
    assert deps["script_sha256"] == v1.script_sha256
    assert deps["deck_sha256"] == "2" * 64
    assert deps["parser_sha256"] == "3" * 64
    assert deps["raw_report_sha256"] == v1.raw_report_sha256
    assert deps["sanity_json_sha256"] == "5" * 64
    assert deps["agent_meta_sha256"] == sha256(
        files.agent_meta_path.read_bytes()
    ).hexdigest()
    assert deps["frozen_sha256"] == sha256(files.frozen_path.read_bytes()).hexdigest()
    assert deps["scoring_original_drc"] == "7" * 64
    refs = payload["references"]
    assert refs["final_gds"] == {"path": str(final_gds), "sha256": v1.gds_sha256}
    assert refs["final_drc"] == {"path": str(final_drc), "sha256": v1.official_report_sha256}
    assert refs["script"]["path"] == str(v1.script_path)
    assert refs["script"]["sha256"] == v1.script_sha256
    assert refs["raw_report"]["path"] == str(v1.raw_report_path)
    assert refs["agent_meta"]["sha256"] == deps["agent_meta_sha256"]


def test_dac_damaged_accepted(tmp_path: Path) -> None:
    files = _files(tmp_path)
    good = _bundle(
        tmp_path,
        "good",
        verification_id="v1",
        gds=b"earlier-complete-gds",
        report=b'{"rules": {}}',
    )
    damaged = _bundle(
        tmp_path,
        "damaged",
        verification_id="v2",
        gds=b"accepted-gds-v2",
        report=b'{"rules": {"x": 1}}',
    )
    damaged.gds_path.write_bytes(b"tampered-after-accept")
    state = _state(
        files.case_dir / "layout-state.json",
        {
            "events": [
                {"event_id": "e1", "decision": "ACCEPTED", "verification_id": "v1"},
                {"event_id": "e2", "decision": "ACCEPTED", "verification_id": "v2"},
            ],
            "baseline": None,
        },
    )
    bindings = MappingProxyType({"v1": good, "v2": damaged})

    sealed = seal_handoff(files, state, bindings)

    assert sealed.status == "INVALID"
    assert sealed.reason != ""
    assert sealed.verification_id == "v2"
    assert sealed.accepted_event_id == "e2"
    assert any(str(damaged.gds_path) in item for item in sealed.damaged)
    assert sealed.final_gds_path is None
    assert not (files.case_dir / "final.gds").exists()
    assert not (files.root / "final.drc.json").exists()
    assert not (files.case_dir / "handoff.json").exists()


def test_dac_bundle_identity_mismatch(tmp_path: Path) -> None:
    files = _files(tmp_path)
    other = _bundle(
        tmp_path,
        "v2",
        verification_id="v2",
        gds=b"other-gds",
        report=b'{"rules": {}}',
    )
    state = _state(
        files.case_dir / "layout-state.json",
        {
            "events": [
                {"event_id": "e1", "decision": "ACCEPTED", "verification_id": "v1"}
            ],
            "baseline": None,
        },
    )

    sealed = seal_handoff(files, state, {"v1": other})

    assert sealed.status == "INVALID"
    assert "binding" in sealed.reason and "identity" in sealed.reason
    assert sealed.verification_id == "v1"
    assert sealed.accepted_event_id == "e1"
    assert sealed.final_gds_path is None
    assert not (files.case_dir / "final.gds").exists()
    assert not (files.root / "final.drc.json").exists()
    assert not (files.case_dir / "handoff.json").exists()
