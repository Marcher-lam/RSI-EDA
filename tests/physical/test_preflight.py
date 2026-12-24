from dataclasses import replace
from decimal import Decimal
from typing import cast

import pytest

from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe

# Controlled records only. The fixture deck is b"controlled deck\n".
DECK_SHA256 = "9f420620b37565e2c20f56563019c7f3b3929b3f44f2983e5c901a1d5c53fc5c"
# SHA-256 of b"changed deck\n".
CHANGED_SHA256 = "833db152fdd81d35c52dfdf57ea949ae55f7f93363c9cfd129007636ef0e7f83"
IMAGE = "sha256:" + "a" * 64
OBSERVED = ProbeRecord(
    source="fixture/run-7",
    klayout_path="/opt/tools/klayout",
    klayout_version="0.30.1",
    deck_path="/input/test.lydrc",
    deck_sha256=DECK_SHA256,
    spacing_rules=frozenset({("TEST.S.1", 42, 0), ("TEST.S.2", 44, 2)}),
)
PROFILE = ProcessProfile(
    observed=OBSERVED,
    approval_source="fixture/pair-policy@3",
    permission_source="fixture/edit-matrix@2",
    klayout_path="/opt/tools/klayout",
    klayout_version="0.30.1",
    deck_sha256=DECK_SHA256,
    top_cell="PAIR_TEST",
    layer=42,
    datatype=0,
    dbu_nm=Decimal("0.5"),
    grid_dbu=4,
    grid_origin_dbu=(2, 0),
    spacing_rule="TEST.S.1",
    scope="full",
)
PINNED = replace(
    PROFILE,
    klayout_path=None,
    klayout_version=None,
    image_digest=IMAGE,
    observed=replace(OBSERVED, image_digest=IMAGE),
)


@pytest.mark.parametrize("profile", [PROFILE, PINNED], ids=["local", "image"])
def test_bound_install(profile: ProcessProfile) -> None:
    result = probe(profile)
    assert isinstance(result, Preflight)
    assert result.runnable
    assert result.gaps == ()
    assert result.profile == profile
    assert result.actual == profile.observed
    assert result.actual.klayout_path == "/opt/tools/klayout"
    assert result.actual.klayout_version == "0.30.1"
    assert result.actual.deck_sha256 == DECK_SHA256
    assert result.actual.source == "fixture/run-7"
    assert result.actual.deck_path == "/input/test.lydrc"
    assert result.profile.approval_source == "fixture/pair-policy@3"
    assert result.profile.permission_source == "fixture/edit-matrix@2"


@pytest.mark.parametrize(
    ("profile", "gaps"),
    [
        pytest.param(
            replace(
                PROFILE,
                spacing_rule=None,
                observed=replace(
                    OBSERVED,
                    klayout_path=None,
                    klayout_version=None,
                    deck_sha256=CHANGED_SHA256,
                ),
            ),
            {
                "missing.klayout_path",
                "missing.klayout_version",
                "unsigned.spacing_rule",
                "mismatch.deck_sha256",
            },
            id="all-three-causes",
        ),
        (
            replace(PROFILE, observed=replace(OBSERVED, klayout_path=None)),
            {"missing.klayout_path"},
        ),
        (replace(PROFILE, spacing_rule=None), {"unsigned.spacing_rule"}),
        (replace(PROFILE, deck_sha256=CHANGED_SHA256), {"mismatch.deck_sha256"}),
        pytest.param(
            ProcessProfile(observed=OBSERVED),
            {
                "unsigned.klayout_path",
                "unsigned.klayout_version",
                "unsigned.deck_sha256",
                "unsigned.top_cell",
                "unsigned.layer",
                "unsigned.datatype",
                "unsigned.dbu_nm",
                "unsigned.grid_dbu",
                "unsigned.grid_origin_dbu",
                "unsigned.spacing_rule",
                "unsigned.scope",
                "unsigned.approval_source",
                "unsigned.permission_source",
            },
            id="observation-cannot-supply-signoff",
        ),
        (replace(PROFILE, permission_source="  "), {"unsigned.permission_source"}),
        (replace(PROFILE, approval_source=None), {"unsigned.approval_source"}),
        (replace(PROFILE, dbu_nm=None), {"unsigned.dbu_nm"}),
        (replace(PROFILE, dbu_nm=Decimal("NaN")), {"invalid.dbu_nm"}),
        (replace(PROFILE, dbu_nm=Decimal("0")), {"invalid.dbu_nm"}),
        (replace(PROFILE, grid_dbu=0), {"invalid.grid_dbu"}),
        (replace(PROFILE, grid_origin_dbu=(False, 0)), {"invalid.grid_origin_dbu"}),
        (replace(PROFILE, layer=-1), {"invalid.layer"}),
        (replace(PROFILE, datatype=False), {"invalid.datatype"}),
        (replace(PROFILE, scope="window"), {"invalid.scope"}),
        (replace(PROFILE, spacing_rule="TEST.S.2"), {"mismatch.spacing_rule"}),
        (replace(PROFILE, layer=44), {"mismatch.spacing_rule"}),
        (replace(PROFILE, datatype=2), {"mismatch.spacing_rule"}),
        (
            replace(PROFILE, observed=replace(OBSERVED, spacing_rules=frozenset())),
            {"missing.spacing_rules"},
        ),
        pytest.param(
            replace(PROFILE, observed=ProbeRecord()),
            {
                "missing.source",
                "missing.klayout_path",
                "missing.klayout_version",
                "missing.deck_path",
                "missing.deck_sha256",
                "missing.spacing_rules",
            },
            id="approval-cannot-supply-observation",
        ),
        (replace(PROFILE, klayout_path="/other/klayout"), {"mismatch.klayout_path"}),
        (replace(PROFILE, klayout_version="0.30.2"), {"mismatch.klayout_version"}),
        (replace(PROFILE, deck_sha256=None), {"unsigned.deck_sha256"}),
        (replace(PROFILE, observed=replace(OBSERVED, source=" ")), {"missing.source"}),
        (
            replace(PROFILE, observed=replace(OBSERVED, deck_path=None)),
            {"missing.deck_path"},
        ),
        (
            replace(PROFILE, observed=replace(OBSERVED, deck_sha256=None)),
            {"missing.deck_sha256"},
        ),
        (
            replace(
                PROFILE,
                deck_sha256="short",
                observed=replace(OBSERVED, deck_sha256="short"),
            ),
            {"invalid.deck_sha256"},
        ),
        (replace(PINNED, observed=OBSERVED), {"missing.image_digest"}),
        (replace(PROFILE, observed=PINNED.observed), {"unsigned.image_digest"}),
        (replace(PINNED, image_digest="sha256:" + "b" * 64), {"mismatch.image_digest"}),
        (
            replace(PINNED, observed=replace(PINNED.observed, klayout_path=None)),
            {"missing.klayout_path"},
        ),
        (
            replace(
                PINNED,
                image_digest="latest",
                observed=replace(OBSERVED, image_digest="latest"),
            ),
            {"invalid.image_digest"},
        ),
        (
            replace(
                PROFILE,
                klayout_path="klayout",
                observed=replace(OBSERVED, klayout_path="klayout"),
            ),
            {"invalid.klayout_path"},
        ),
        (
            replace(PINNED, observed=replace(PINNED.observed, deck_path="test.lydrc")),
            {"invalid.deck_path"},
        ),
        pytest.param(
            replace(
                PROFILE,
                observed=replace(
                    OBSERVED, spacing_rules=frozenset({("TEST.S.1", 42, False)})
                ),
            ),
            {"invalid.spacing_rules"},
            id="boolean-is-not-datatype-zero",
        ),
        pytest.param(
            replace(PROFILE, dbu_nm=cast(Decimal, 0.5)),
            {"invalid.dbu_nm"},
            id="inexact-input-type",
        ),
        pytest.param(
            replace(
                PINNED,
                observed=replace(
                    PINNED.observed,
                    klayout_path=" ",
                    deck_path=" ",
                    deck_sha256=" ",
                    image_digest=" ",
                ),
            ),
            {
                "missing.klayout_path",
                "missing.deck_path",
                "missing.deck_sha256",
                "missing.image_digest",
            },
            id="blank-measurements-are-missing",
        ),
    ],
)
def test_missing_tool(profile: ProcessProfile, gaps: set[str]) -> None:
    result = probe(profile)
    assert not result.runnable
    assert set(result.gaps) == gaps
    assert result.actual == profile.observed
    assert result.profile == profile

    # Changing the bound profile must not carry over an earlier approval.
    rebound = replace(probe(PROFILE), profile=profile)
    assert not rebound.runnable
    assert set(rebound.gaps) == gaps
