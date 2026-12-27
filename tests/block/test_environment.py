"""D02: verify RSI-EDA against the registered read-only benchmark."""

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


def _installation(root: Path) -> Installation:
    return Installation(
        image_tag="rsi-eda-dac26-test:latest",
        image_digest=_DIGEST,
        klayout_version="0.30.1",
        python_version="3.6.8",
        dependencies=(("lxml", "4.9.3"), ("networkx", "2.5.1"), ("shapely", "2.0.6")),
        benchmark_arg=str(root),
        fixed_deck_sha256=sha256(_DECK).hexdigest(),
        read_only=True,
        network_disabled=True,
    )


def _profile(root: Path, before: Installation | None = None) -> InstallProfile:
    expected = _installation(root)
    measured = {"RSI-EDA:before": before if before is not None else expected}
    return InstallProfile(expected=expected, measured=measured)


def test_dac_install_identity(tmp_path: Path) -> None:
    root = _bench(tmp_path / "bench")
    assets = inventory(root, _CASE)
    profile = _profile(root)

    check = check_install(assets, profile, "RSI-EDA", "before")

    assert isinstance(check, InstallCheck)
    assert check.system == "RSI-EDA" and check.phase == "before"
    assert check.valid
    assert check.issues == ()
    assert check.versions == {"klayout": "0.30.1", "python": "3.6.8"}
    assert dict(check.dependencies) == {
        "lxml": "4.9.3",
        "networkx": "2.5.1",
        "shapely": "2.0.6",
    }

    # Even matching registrations and measurements cannot substitute another root.
    wrong = _profile(tmp_path / "other")
    assert not check_install(assets, wrong, "RSI-EDA", "before").valid
    mismatched = replace(wrong, expected=profile.expected)
    assert not check_install(assets, mismatched, "RSI-EDA", "before").valid
    wrong_registration = replace(profile, expected=wrong.expected)
    bad = check_install(assets, wrong_registration, "RSI-EDA", "before")
    assert not bad.valid and "mismatch.install_root@before" in bad.issues
    assert not check_install(assets, profile, "RSI-EDA", "after").valid
    foreign = replace(profile, measured={"other:before": _installation(root)})
    assert not check_install(assets, foreign, "other", "before").valid
    missing = check_install(assets, foreign, "RSI-EDA", "before")
    assert missing.issues == ("missing_measurement@before",)


def test_single_root_accepts_prior_rsi_eda_measurements(tmp_path: Path) -> None:
    root = _bench(tmp_path / "bench")
    assets = inventory(root, _CASE)
    current = _installation(root)
    previous = Installation(
        current.image_tag, current.image_digest, current.klayout_version,
        current.python_version, current.dependencies, str(root), str(root),
        current.fixed_deck_sha256, True, True,
    )
    assert check_install(assets, _profile(root, previous), "RSI-EDA", "before").valid
    wrong_mount = replace(previous, mounted_root=str(tmp_path / "other"))
    assert not check_install(assets, _profile(root, wrong_mount), "RSI-EDA", "before").valid
    for incomplete in (
        replace(current, fixed_deck_sha256=""),
        replace(current, read_only=False),
        replace(current, network_disabled=False),
    ):
        partial = replace(_profile(root), expected=incomplete)
        assert not check_install(assets, partial, "RSI-EDA", "before").valid
        assert not check_install(assets, _profile(root, incomplete), "RSI-EDA", "before").valid


def test_dac_tag_drift(tmp_path: Path) -> None:
    root = _bench(tmp_path / "bench")
    assets = inventory(root, _CASE)
    before = _installation(root)
    base = _profile(root, before=before)

    repointed = replace(before, image_digest=_OTHER)
    profile = replace(base, measured={**base.measured, "RSI-EDA:after": repointed})
    drifted = check_install(assets, profile, "RSI-EDA", "after")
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
    profile = replace(base, measured={**base.measured, "RSI-EDA:after": other_deck})
    deck = check_install(assets, profile, "RSI-EDA", "after")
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
    profile = replace(base, measured={**base.measured, "RSI-EDA:before": changed})
    registered = check_install(refreshed, profile, "RSI-EDA", "before")
    assert registered.phase == "before"
    assert not registered.valid
    assert any(
        "deck_sha256" in issue and "@before" in issue for issue in registered.issues
    )
