from dataclasses import asdict, replace
from typing import cast

import pytest

from rsi_eda.synthetic.pair import Budget, Grant, Grid
from rsi_eda.wide.catalog import (
    Domain, Permissions, Provenance, Reference, Template, register_template,
)

ACTION = Grant(owner="VIA", definition="rect", layer=20, datatype=0,
               action="translate_x", placements=("near", "far"))
SOURCE = Provenance("cells", "mother1", "a" * 64, "development", "dev-grant")
POLICY = Permissions((SOURCE,), (ACTION,), Budget(max_actions=8, max_drc=4, timeout_s=120))
TEMPLATE = Template(
    "shared_via", "v1", "transfer", "complex", "open",
    ("near", "far", "pin"), (Domain("dx", -6, 9),), (ACTION,),
    Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"), POLICY.limits,
)


def test_wide_template_bounds() -> None:
    opened = register_template(TEMPLATE, SOURCE, POLICY)
    assert opened.spec.complexity == "complex" and opened.spec.reference is None
    required = replace(TEMPLATE, solvability="solvable")
    with pytest.raises(ValueError, match="reference"):
        register_template(required, SOURCE, POLICY)
    reference = Reference("b" * 64, (ACTION,))
    solved = register_template(replace(required, reference=reference), SOURCE, POLICY)
    assert solved.reference_pending and solved.spec.complexity == opened.spec.complexity
    assert opened.digest != solved.digest
    partial = replace(ACTION, placements=("near",))
    for illegal in (
        replace(required, reference=replace(reference, actions=(partial,))),
        replace(TEMPLATE, actions=(partial,)), replace(TEMPLATE, name="/tmp/t"),
        replace(TEMPLATE, limits=replace(POLICY.limits, max_actions=9)),
        replace(TEMPLATE, domains=(Domain("dx", 1, 0),)),
        replace(TEMPLATE, roles=("exec(x)", "near", "far")),
    ):
        with pytest.raises(ValueError):
            register_template(illegal, SOURCE, POLICY)
    for field in ("deck", "path", "code", "allow_edit"):
        raw = {**asdict(TEMPLATE), field: "custom.drc"}
        with pytest.raises(ValueError):
            register_template(cast(Template, raw), SOURCE, POLICY)


def test_wide_source_deny() -> None:
    catalog = []
    for denied in (
        replace(SOURCE, origin="reserved_block_crop"),
        replace(SOURCE, origin="evaluation_patch"),
        replace(SOURCE, origin="acceptance"),
        replace(SOURCE, license_id=""), replace(SOURCE, source="../material"),
        replace(SOURCE, material_digest="unverified"),
    ):
        with pytest.raises(ValueError):
            catalog.append(register_template(TEMPLATE, denied, replace(POLICY, development=(denied,))))
    for unlisted in (SOURCE, replace(SOURCE, material_digest="c" * 64)):
        with pytest.raises(ValueError):
            catalog.append(register_template(TEMPLATE, unlisted, replace(POLICY, development=())))
    with pytest.raises(ValueError):
        catalog.append(register_template(TEMPLATE, replace(SOURCE, family_id="other"), POLICY))
    assert not catalog
    flat = replace(TEMPLATE, kind="mechanism")
    assert register_template(flat, SOURCE, POLICY).source == SOURCE


def test_reference_must_use_typed_grants() -> None:
    bad = Reference("c" * 64, (replace(ACTION, datatype=False),))
    with pytest.raises(ValueError, match="reference"):
        register_template(replace(TEMPLATE, solvability="solvable", reference=bad), SOURCE, POLICY)
