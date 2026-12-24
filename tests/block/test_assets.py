"""D01: inventory the official DAC26 block inputs from one read-only bench."""

from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.block.assets import (
    BLOCKS,
    BLOCK_MATERIALS,
    COMMON_DEPENDENCIES,
    AssetMissing,
    inventory,
    require,
)

_CASE = "Block2"

_CONTENT = {
    "testcase/asap7/asap7.lydrc": b"deck-bytes",
    f"testcase/asap7/block/layout_script/{_CASE}.py": b"script-bytes",
    f"testcase/asap7/block/gds/{_CASE}.gds": b"gds-bytes",
    f"testcase/asap7/block/drc_report/{_CASE}.drc.json": b"report-bytes",
    "evaluator/process_klayout_reports.py": b"parser-bytes",
    "evaluator/sanity_check.py": b"sanity-bytes",
    "evaluator/score_repair.py": b"score-bytes",
}


def _bench(root: Path, *, omit: tuple[str, ...] = ()) -> Path:
    for name, content in _CONTENT.items():
        if name in omit:
            continue
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def test_dac_asset_set(tmp_path: Path) -> None:
    bench = _bench(tmp_path / "bench")
    assets = inventory(bench, _CASE)

    assert assets.case == _CASE
    assert assets.root == bench.resolve()
    assert assets.runnable
    assert assets.missing == ()
    assert set(assets.entries) == set(BLOCK_MATERIALS) | set(COMMON_DEPENDENCIES)
    assert [item.name for item in assets.block_materials] == list(BLOCK_MATERIALS)
    assert [item.name for item in assets.common_dependencies] == list(
        COMMON_DEPENDENCIES
    )
    expected = {
        "layout_script": _CONTENT[f"testcase/asap7/block/layout_script/{_CASE}.py"],
        "gds": _CONTENT[f"testcase/asap7/block/gds/{_CASE}.gds"],
        "drc_report": _CONTENT[f"testcase/asap7/block/drc_report/{_CASE}.drc.json"],
        "deck": _CONTENT["testcase/asap7/asap7.lydrc"],
        "process_klayout_reports": _CONTENT["evaluator/process_klayout_reports.py"],
        "sanity_check": _CONTENT["evaluator/sanity_check.py"],
        "score_repair": _CONTENT["evaluator/score_repair.py"],
    }
    for name, item in assets.entries.items():
        assert item.name == name
        assert item.sha256 == sha256(expected[name]).hexdigest()
        assert item.path.is_absolute()
        assert item.path.is_relative_to(bench.resolve())
    assert require(assets) is assets
    assert "Block2" in BLOCKS and len(BLOCKS) == 7

    with pytest.raises(ValueError):
        inventory(bench, "Block9")


def test_dac_original_missing(tmp_path: Path) -> None:
    case = _CASE
    bench = _bench(tmp_path / "bench")
    report = bench / f"testcase/asap7/block/drc_report/{case}.drc.json"
    report.unlink()
    output = tmp_path / "out"
    rerun = output / f"testcase/asap7/block/drc_report/{case}.drc.json"
    rerun.parent.mkdir(parents=True)
    rerun.write_bytes(b"rerun-report")

    assets = inventory(bench, case)

    assert not assets.runnable
    assert assets.missing == ("drc_report",)
    assert assets.entries["drc_report"].path == report
    assert assets.entries["drc_report"].sha256 is None
    with pytest.raises(AssetMissing) as excinfo:
        require(assets)
    assert excinfo.value.missing == ("drc_report",)

    # A symlink that escapes the bench is never accepted as the official file.
    report.symlink_to(rerun)
    escaped = inventory(bench, case)
    assert escaped.missing == ("drc_report",)
    assert not escaped.runnable
