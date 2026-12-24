"""D13: create the exclusive output root, timer and official file contract."""

import json
from pathlib import Path

import pytest

from rsi_eda.block.run_files import RunFiles, open_run


class FakeClock:
    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


def test_dac_timer_boundary(tmp_path: Path) -> None:
    clock = FakeClock(100.0)
    out = tmp_path / "out"
    frozen = {"case": "Block2", "view": {"id": "v1", "sha256": "a" * 64}}

    files = open_run(out, frozen, clock)

    assert isinstance(files, RunFiles)
    assert files.root == out
    assert files.case == "Block2"
    assert files.frozen_path == out / "frozen.json"
    assert json.loads((out / "frozen.json").read_text()) == frozen
    assert files.model_log_path == out / "model.jsonl"

    clock.advance(3.0)
    assert files.mark("load") == 3.0
    clock.advance(4.0)
    assert files.mark("infer") == 7.0
    clock.advance(2.0)
    assert files.mark("check") == 9.0
    clock.advance(1.0)
    assert files.mark("deliver") == 10.0
    assert [name for name, _ in files.stages] == ["load", "infer", "check", "deliver"]

    meta = files.finish(agent_status="success", tokens={"input_tokens": 5})
    assert meta["agent_status"] == "success"
    assert meta["agent_runtime_seconds"] == 10.0
    assert meta["tokens"] == {"input_tokens": 5}
    saved = json.loads(files.agent_meta_path.read_text())
    assert saved["agent_runtime_seconds"] == 10.0
    assert saved["agent_status"] == "success"

    # Time spent in external scoring is excluded after the timer stops.
    clock.advance(7.0)
    assert files.elapsed() == 10.0
    assert json.loads(files.agent_meta_path.read_text())["agent_runtime_seconds"] == 10.0

    files.log_model(
        {
            "prompt": "hello",
            "api_key": "secret-value",
            "authorization": "Bearer token",
            "nested": {"token": "t", "count": 2},
            "items": [{"password": "p"}, "plain"],
        }
    )
    text = files.model_log_path.read_text()
    assert "secret-value" not in text and "Bearer token" not in text
    entry = json.loads(text.splitlines()[0])
    assert entry["prompt"] == "hello"
    assert entry["api_key"] == "[REDACTED]"
    assert entry["authorization"] == "[REDACTED]"
    assert entry["nested"] == {"token": "[REDACTED]", "count": 2}
    assert entry["items"] == [{"password": "[REDACTED]"}, "plain"]

    preview = files.preview_dir(1)
    drc = files.drc_dir(1)
    preview2 = files.preview_dir(2)
    assert preview == out / "Block2" / "geometry" / "preview-001"
    assert preview2 == out / "Block2" / "geometry" / "preview-002"
    assert drc == out / "Block2" / "geometry" / "drc-001"
    assert preview.is_dir() and drc.is_dir() and preview != drc
    with pytest.raises(FileExistsError):
        files.preview_dir(1)


def test_dac_output_conflict(tmp_path: Path) -> None:
    clock = FakeClock(500.0)
    existing = tmp_path / "existing"
    existing.mkdir()
    sentinel = existing / "sentinel.txt"
    sentinel.write_text("keep")

    with pytest.raises(FileExistsError):
        open_run(existing, {"case": "Block2"}, clock)
    assert sentinel.read_text() == "keep"
    assert sorted(p.name for p in existing.iterdir()) == ["sentinel.txt"]
    assert not (existing / "frozen.json").exists()

    fresh = tmp_path / "fresh"
    files = open_run(fresh, {"case": "Block2"}, clock)
    clock.advance(1.5)
    files.mark("preload")
    clock.advance(0.5)
    invalid = files.fail(
        "preload",
        "model preload failed",
        costs={"api": 0, "drc": 0},
        recoverable=True,
        recover_to="retry-after-credentials",
    )
    assert invalid["stage"] == "preload"
    assert invalid["reason"] == "model preload failed"
    assert invalid["costs"] == {"api": 0, "drc": 0}
    assert invalid["recoverable"] is True
    assert invalid["recover_to"] == "retry-after-credentials"
    assert invalid["agent_runtime_seconds"] == 2.0
    assert invalid["case"] == "Block2"
    for path in (fresh / "invalid.json", fresh / "Block2" / "invalid.json"):
        assert json.loads(path.read_text()) == invalid
    clock.advance(10.0)
    assert files.elapsed() == 2.0
