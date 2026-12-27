import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.session import PROMPT, Frozen
from rsi_eda.evaluation import manifest as m
from rsi_eda.evaluation.pair_plan import plan_pairs
from rsi_eda.memory.request import canonical_digest
from rsi_eda.tools.preview import Limits as PreviewLimits

from .test_pair_plan import D, LEDGER, ORDER, SPLIT, W

if TYPE_CHECKING:
    from test_run import Bench
else:
    from tests.repair.test_run import Bench


def digest(content: bytes) -> str:
    return sha256(content).hexdigest()


PLAN = plan_pairs("E2", SPLIT, (W, D), LEDGER, 2, ORDER)
DIGEST = "5" * 64
DATA = m.Input("case", "a" * 64, digest(b"base"), DIGEST, digest(b"orig"),
               "top", digest(b"base"), "c1")
VIEW = m.Memory("snap", "commit1", DIGEST, "text-1", DIGEST, DIGEST, "empty")
PHYSICAL = m.Physical("0.30.14", DIGEST, DIGEST, 1000, DIGEST, DIGEST, DIGEST, DIGEST,
                      digest(b"fixture-scorer"), DIGEST)
LIMITS = m.RepairLimits(
    ProgramLimits(source_bytes=8192, nodes=2000, steps=2000, depth=16,
                  calls=32, values=400_000, seconds=60.0),
    PreviewLimits(relations=256, objects=12), 2000, 200, True)
ACTOR = Frozen(route="local", parameters={}, prompt=PROMPT)
PROFILE = m.Profile(
    inputs=(DATA,), physical=PHYSICAL, memory=(VIEW, VIEW),
    adapters=("rsi_eda-v1", "rsi_eda-v1"), route=ACTOR.route, effort="none",
    prompt=digest(PROMPT.encode()), history=DIGEST, tools=DIGEST, protections=DIGEST,
    connections=DIGEST, marker_key="official", timeout=0, retries=1, primary="score",
    limits=LIMITS, actor_frozen=ACTOR.digest, actor_rules=canonical_digest(Bench().opening().rules))


def store(root: Path) -> m.Registry:
    return m.Registry(root / "pins", root / "archive", root / "invalid")


def test_eval_registry_pin(tmp_path: Path) -> None:
    registry = store(tmp_path)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    blob = (registry.archive / ref.key / "manifest.json").read_bytes()
    assert digest(blob) == ref.digest
    public = json.loads(blob)
    assert public["denominator"] == 2
    assert [a["system"] for a in public["plan"]["arms"]] == ["RSI-EDA", "RSI-EDA"]
    changed = replace(PROFILE, route="changed")
    new = m.freeze_manifest(PLAN, changed, registry)
    assert ref.digest != new.digest and ref.key != new.key
    with pytest.raises(ValueError, match="dependencies"):
        m.resolve_manifest(ref, registry, PLAN, changed)
    frozen = m.resolve_manifest(ref, registry, PLAN, PROFILE)
    result = frozen.append("result", b"original")
    with pytest.raises(FileExistsError):
        frozen.append("result", b"replacement")
    assert result.read_bytes() == b"original"
    assert not (tmp_path / "invalid").exists()


def test_eval_registry_drift(tmp_path: Path) -> None:
    registry = store(tmp_path)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    for i, drift in enumerate((
        replace(PROFILE, memory=(VIEW, replace(VIEW, view_digest="6" * 64))),
        replace(PROFILE, memory=(VIEW, replace(VIEW, kind="text", revisions=(("r", 0),)))),
        replace(PROFILE, route="${route}"),
        replace(PROFILE, physical=replace(PHYSICAL, deck="8" * 64)),
        replace(PROFILE, actor_rules="8" * 64), replace(PROFILE, actor_frozen="9" * 64),
    ), 1):
        with pytest.raises(ValueError, match="invalid manifest"):
            m.resolve_manifest(ref, registry, PLAN, drift, record_invalid=True)
        records = list((tmp_path / "invalid" / ref.key).iterdir())
        assert len(records) == i and all(p.stat().st_size > 0 for p in records)
    m.resolve_manifest(ref, registry, PLAN, PROFILE).audit()


def test_read_only_audit_does_not_repair_or_publish_to_an_unregistered_path(tmp_path: Path) -> None:
    registry = store(tmp_path)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    frozen = m.resolve_manifest(ref, registry, PLAN, PROFILE)
    manifest = registry.archive / ref.key / "manifest.json"
    manifest.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="manifest mismatch"):
        frozen.audit()
    assert not (tmp_path / "invalid").exists() and manifest.read_bytes() == b"tampered"
    for unregistered in (replace(registry, pins=tmp_path / "other"),
                         replace(registry, diagnostics=tmp_path / "other")):
        with pytest.raises(ValueError, match="unregistered"):
            m.resolve_manifest(ref, unregistered, PLAN, PROFILE, record_invalid=True)
    assert not (tmp_path / "other").exists()
    (registry.pins / ref.key).write_bytes(b"swapped")
    with pytest.raises(ValueError, match="registration"):
        m.resolve_manifest(ref, registry, PLAN, PROFILE, record_invalid=True)
    assert not (tmp_path / "invalid").exists()


def test_registered_storage_does_not_overlap_or_expose_source_paths(tmp_path: Path) -> None:
    source = tmp_path / "protected"
    source.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    profile = replace(PROFILE, memory=(replace(VIEW, read_only=(str(source),)), VIEW))
    registry = store(tmp_path)
    for path in (source, source / "runs", source.parent, alias / "runs", tmp_path / "PROTECTED"):
        with pytest.raises(ValueError):
            m.freeze_manifest(PLAN, profile, replace(registry, archive=path))
    assert not registry.pins.exists() and not list(source.iterdir())
    ref = m.freeze_manifest(PLAN, profile, registry)
    assert str(source).encode() not in (registry.archive / ref.key / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="unregistered"):
        m.resolve_manifest(ref, registry, PLAN, PROFILE, record_invalid=True)
    assert not (tmp_path / "invalid").exists()


def test_symlink_loop_at_a_registered_location_is_an_invalid_manifest(tmp_path: Path) -> None:
    registry = store(tmp_path)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    registry.archive.rename(tmp_path / "original")
    registry.archive.symlink_to(registry.archive)
    with pytest.raises(ValueError, match="invalid manifest"):
        m.resolve_manifest(ref, registry, PLAN, PROFILE, record_invalid=True)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("bad", (
    replace(PROFILE, route="TBD"),
    replace(PROFILE, primary="TODO"),
    replace(PROFILE, concurrency=True),
    replace(PROFILE, limits=replace(LIMITS, step_dbu=0)),
    replace(PROFILE, limits=replace(LIMITS, reach_dbu=-1)),
))
def test_incomplete_or_malformed_policy_never_gets_a_pin(tmp_path: Path, bad: m.Profile) -> None:
    registry = store(tmp_path)
    with pytest.raises(ValueError):
        m.freeze_manifest(PLAN, bad, registry)
    assert not registry.pins.exists() and not registry.archive.exists()


@pytest.mark.parametrize("field", ("inputs", "memory", "adapters", "revisions", "revision",
                                   "read_only", "further", "protected"))
def test_mutable_profile_arrays_cannot_survive_registration(tmp_path: Path, field: str) -> None:
    from typing import cast

    profile = PROFILE
    registry = store(tmp_path)
    if field == "inputs":
        profile = replace(PROFILE, inputs=cast(tuple[m.Input, ...], [DATA]))
    elif field == "memory":
        profile = replace(PROFILE, memory=cast(tuple[m.Memory, m.Memory], [VIEW, VIEW]))
    elif field == "adapters":
        profile = replace(PROFILE, adapters=cast(tuple[str, str], list(PROFILE.adapters)))
    elif field == "read_only":
        profile = replace(PROFILE, memory=(VIEW, replace(VIEW, read_only=cast(tuple[str, ...], []))))
    elif field == "further":
        offsets = cast(tuple[int, int, int, int], [0, 0, 0, 0])
        preview = replace(LIMITS.view, further=offsets)
        profile = replace(PROFILE, limits=replace(LIMITS, view=preview))
    elif field == "protected":
        registry = replace(registry, protected=cast(tuple[Path, ...], []))
    else:
        entries = cast(tuple[tuple[str, int], ...], [] if field == "revisions" else (["item", 1],))
        profile = replace(PROFILE, memory=(VIEW, replace(VIEW, kind="text", revisions=entries)))
    with pytest.raises(ValueError, match="immutable"):
        m.freeze_manifest(PLAN, profile, registry)
    assert not registry.archive.exists() and not registry.pins.exists()
    ref = m.freeze_manifest(PLAN, PROFILE, store(tmp_path))
    with pytest.raises(ValueError, match="immutable"):
        m.resolve_manifest(ref, registry, PLAN, profile)


def test_bad_revision_type_is_reported_without_rewriting_the_archive(tmp_path: Path) -> None:
    from typing import cast

    registry = store(tmp_path)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    bad = replace(VIEW, kind="text", revisions=((cast(str, 1), 1),))
    with pytest.raises(ValueError, match="invalid memory entry"):
        m.resolve_manifest(ref, registry, PLAN, replace(PROFILE, memory=(VIEW, bad)),
                           record_invalid=True)
    error, = (tmp_path / "invalid" / ref.key).iterdir()
    assert error.read_text() == "invalid memory entry"
    m.resolve_manifest(ref, registry, PLAN, PROFILE).audit()


def test_e2_reports_drs_minus_wide_only(tmp_path: Path) -> None:
    registry = store(tmp_path)
    with pytest.raises(ValueError, match="policy"):
        m.freeze_manifest(PLAN, replace(PROFILE, direction="left-right"), registry)
    assert not registry.archive.exists() and not registry.pins.exists()


@pytest.mark.parametrize("field", ("program", "view", "physical", "input", "memory", "limits"))
def test_equal_json_cannot_replace_typed_frozen_records(tmp_path: Path, field: str) -> None:
    from dataclasses import asdict
    from typing import cast

    alternatives = {
        "program": replace(PROFILE, limits=replace(
            LIMITS, program=cast(ProgramLimits, asdict(LIMITS.program)))),
        "view": replace(PROFILE, limits=replace(LIMITS, view=cast(PreviewLimits, asdict(LIMITS.view)))),
        "physical": replace(PROFILE, physical=cast(m.Physical, asdict(PHYSICAL))),
        "input": replace(PROFILE, inputs=(cast(m.Input, asdict(DATA)),)),
        "memory": replace(PROFILE, memory=(VIEW, cast(m.Memory, asdict(VIEW)))),
        "limits": replace(PROFILE, limits=cast(m.RepairLimits, asdict(LIMITS))),
    }
    bad = alternatives[field]
    assert asdict(bad) == asdict(PROFILE)
    registry = store(tmp_path)
    with pytest.raises(ValueError, match="typed"):
        m.freeze_manifest(PLAN, bad, registry)
    ref = m.freeze_manifest(PLAN, PROFILE, registry)
    with pytest.raises(ValueError, match="typed"):
        m.resolve_manifest(ref, registry, PLAN, bad)
