"""D02: compare the measured installation of B and H against one registration."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.block.assets import inventory
from rsi_eda.block.environment import (
    InstallCheck,
    Installation,
    InstallProfile,
    check_install,
)

_CASE = "Block2"
_DECK = b"deck-bytes"
_DIGEST = "sha256:" + "a" * 64
_OTHER = "sha256:" + "b" * 64


def _bench(root: Path) -> Path:
    content = {
        "testcase/asap7/asap7.lydrc": _DECK,
        f"testcase/asap7/block/layout_script/{_CASE}.py": b"script-bytes",
        f"testcase/asap7/block/gds/{_CASE}.gds": b"gds-bytes",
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


def _installation(root: Path, *, system: str = "B") -> Installation:
    fixed = str(root)
    return Installation(
        image_tag="drc-benchmark-repair:latest",
        image_digest=_DIGEST,
        klayout_version="0.30.1",
        python_version="3.6.8",
        dependencies=(("lxml", "4.9.3"), ("networkx", "2.5.1"), ("shapely", "2.0.6")),
        benchmark_arg=fixed,
        fixed_install=fixed,
        fixed_deck_sha256=sha256(_DECK).hexdigest(),
        read_only=True,
        network_disabled=True,
        participant=(("cla_materials", "c" * 64), ("code", "d" * 64), ("fixture", "e" * 64))
        if system == "B"
        else (),
    )


def _profile(root: Path, before: Installation | None = None) -> InstallProfile:
    expected = _installation(root, system="B")
    measured = {
        "B:before": before if before is not None else expected,
        "H:before": _installation(root, system="H"),
    }
    return InstallProfile(expected=expected, measured=measured)


def test_dac_install_identity(tmp_path: Path) -> None:
    root = _bench(tmp_path / "bench")
    assets = inventory(root, _CASE)
    profile = _profile(root)

    check = check_install(assets, profile, "B", "before")

    assert isinstance(check, InstallCheck)
    assert check.system == "B" and check.phase == "before"
    assert check.valid
    assert check.issues == ()
    assert check.versions == {"klayout": "0.30.1", "python": "3.6.8"}
    assert dict(check.dependencies) == {
        "lxml": "4.9.3",
        "networkx": "2.5.1",
        "shapely": "2.0.6",
    }
    assert dict(check.participant_dependencies) == {
        "cla_materials": "c" * 64,
        "code": "d" * 64,
        "fixture": "e" * 64,
    }
    assert not set(check.dependencies) & set(check.participant_dependencies)

    # Two B entry points that resolve to different installs are refused.
    split = replace(_installation(root), fixed_install=str(tmp_path / "other"))
    bad = check_install(assets, _profile(root, before=split), "B", "before")
    assert not bad.valid
    assert any("install" in issue for issue in bad.issues)


def test_dac_tag_drift(tmp_path: Path) -> None:
    root = _bench(tmp_path / "bench")
    assets = inventory(root, _CASE)
    before = _installation(root)
    base = _profile(root, before=before)

    repointed = replace(before, image_digest=_OTHER)
    profile = replace(base, measured={**base.measured, "B:after": repointed})
    drifted = check_install(assets, profile, "B", "after")
    assert drifted.phase == "after"
    assert not drifted.valid
    assert any(
        "image_digest" in issue and "@after" in issue for issue in drifted.issues
    )
    assert any(
        "image_tag_repointed" in issue and "@after" in issue
        for issue in drifted.issues
    )

    other_deck = replace(before, fixed_deck_sha256="f" * 64)
    profile = replace(base, measured={**base.measured, "B:after": other_deck})
    deck = check_install(assets, profile, "B", "after")
    assert deck.phase == "after"
    assert not deck.valid
    assert any("deck_sha256" in issue and "@after" in issue for issue in deck.issues)

    # The registered deck digest stays authoritative even when the measured
    # value and the re-inventoried manifest agree on the changed bytes.
    (root / "testcase/asap7/asap7.lydrc").write_bytes(b"changed-deck")
    refreshed = inventory(root, _CASE)
    new_digest = sha256(b"changed-deck").hexdigest()
    assert refreshed.entries["deck"].sha256 == new_digest
    changed = replace(before, fixed_deck_sha256=new_digest)
    profile = replace(base, measured={**base.measured, "B:before": changed})
    registered = check_install(refreshed, profile, "B", "before")
    assert registered.phase == "before"
    assert not registered.valid
    assert any(
        "deck_sha256" in issue and "@before" in issue for issue in registered.issues
    )
