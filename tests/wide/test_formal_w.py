"""Formal W joint launch: DeepSeek Explore joined to the registered W99 launch."""
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.wide.formal_w import launch_joint_formal

from .test_coverage import seal
from .test_explore import fixture
from .test_run import recording


def _approved_root(raw: Path) -> str:
    raw.mkdir()
    name = "formal-w-test"
    budget = "1" * 64
    manifest = seal(raw / "request.json", dict(
        run_id=raw.name, scope=name, attempts=1, retry=False, exclusive_output=str(raw),
        budget_sha256=budget, approved=False, operator="fixture", batch_id="b", explore={}))
    refs: dict[str, dict[str, Any]] = {}
    for role in ("user", "s0"):
        quote = f"offline fixture {role} has no authority"
        text = quote.encode()
        (raw / f"{role}.md").write_bytes(text)
        ref = dict(approved=True, request_sha256=manifest, scope=name, budget_sha256=budget,
                   decision="approve_execution", attempts=1, retries=0, role=role,
                   original_checked=True, operator="fixture", grant=quote, source=role,
                   statement_sha256=sha256(text).hexdigest())
        seal(raw / f"{role}.json", ref)
        refs[role] = ref
    seal(raw / "approvals.json", refs)
    return manifest


def test_formal_joint_launch_checks_the_registered_explore_request(tmp_path: Path) -> None:
    batch, _, _ = recording(tmp_path / "rec")
    raw = tmp_path / "isolated"
    manifest = _approved_root(raw)
    _, registry, audit = fixture(tmp_path / "ask.json")
    called: list[object] = []
    with pytest.raises(ValueError, match="unregistered Explore request"):
        launch_joint_formal(raw, manifest, batch.plan, registry, audit, None,  # type: ignore[arg-type]
                            called.append)
    assert not called
