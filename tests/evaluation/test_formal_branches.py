"""E11 formal fork: a settled formal prefix into continue_wide and paired_drs."""
import json
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.drs.settlement import fork_controlled
from rsi_eda.evaluation.branches import ForkPolicy
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.formal_branches import (
    DrsIncrement,
    FormalForkDrivers,
    FormalForkPolicy,
    WideIncrement,
    fork_formal_e2,
    load_formal_prefix,
)
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.wide.prefix import Prefix
from rsi_eda.wide.run import run_wide

from .test_branches import INCREMENT, scenario


def formal_prefix(tmp_path: Path) -> tuple[Path, str, str, Prefix, ForkPolicy]:
    """A settled prefix filed as the formal ``prefix.json`` with its index pin."""
    root = tmp_path / "world"
    root.mkdir()
    parent, config = scenario(root)
    formal = tmp_path / "formal"
    formal.mkdir()
    ref = formal / "prefix.json"
    ref.write_bytes(parent.ref.read_bytes())
    digest = sha256(ref.read_bytes()).hexdigest()
    index = formal / "index.json"
    index.write_bytes(json.dumps(
        {"version": 1, "prefix": str(ref), "digest": digest}).encode())
    return ref, digest, sha256(index.read_bytes()).hexdigest(), parent, config


def test_load_formal_prefix_verifies_the_settled_prefix(tmp_path: Path) -> None:
    ref, digest, index_sha, parent, _ = formal_prefix(tmp_path)
    loaded = load_formal_prefix(ref, digest, index_sha)
    assert loaded.digest == digest == parent.digest and loaded.index_sha == index_sha
    assert loaded.ref == ref and loaded.index == ref.parent / "index.json"
    assert loaded.spent.api and loaded.reserved.drc >= loaded.spent.drc
    with pytest.raises(ValueError, match="formal prefix"):
        load_formal_prefix(ref.parent / "controlled-prefix.json", digest, index_sha)
    with pytest.raises(ValueError):
        load_formal_prefix(ref, "0" * 64, index_sha)
    with pytest.raises(ValueError, match="pin"):
        load_formal_prefix(ref, digest, "0" * 64)
    index = ref.parent / "index.json"
    original = index.read_bytes()
    broken = json.loads(original)
    broken["digest"] = "0" * 64
    index.write_bytes(json.dumps(broken).encode())
    with pytest.raises(ValueError, match="bind"):
        load_formal_prefix(ref, digest, sha256(index.read_bytes()).hexdigest())
    index.write_bytes(original)


def test_formal_fork_publishes_two_equal_formal_views(tmp_path: Path) -> None:
    ref, digest, index_sha, parent, config = formal_prefix(tmp_path)

    def wide(prefix: Prefix, increment: Resources, out: Path) -> WideIncrement:
        result = run_wide(config.wide, ObjectStore(Path(prefix.state["memory"])),
                          policy=config.settlement, output=out,
                          expected_digest=config.recording_digest, workers=1)
        return WideIncrement(index=result.prefix.ref)

    def drs(prefix: Prefix, increment: Resources, out: Path) -> DrsIncrement:
        out.mkdir()
        fork_controlled(parent, out / "memory", config.settlement.registry)
        index = out / "index.json"
        index.write_bytes(json.dumps(dict(
            formal=True, controlled=False, pending="",
            prefix=prefix.digest, index_sha=index_sha,
            spent=4, remaining=increment.drc - 4,
            ledger=dict(spent=4, remaining=increment.drc - 4),
            learn=dict(published=False), receipt=None)).encode())
        return DrsIncrement(index=index)

    policy = FormalForkPolicy(tmp_path / "fork", INCREMENT, config.settlement)
    views = fork_formal_e2(ref, digest, index_sha, policy,
                           FormalForkDrivers(wide=wide, drs=drs))
    w, d = views.wide, views.drs
    assert w.bill.arm == "continue_wide" and d.bill.arm == "paired_drs"
    assert w.bill.prefix == d.bill.prefix == digest
    assert w.bill.increment == d.bill.increment == INCREMENT
    assert w.session != d.session and w.store != d.store
    assert not w.bill.stalled and not d.stalled
    assert w.bill.spent and w.bill.spent.api and w.bill.spent.drc
    assert w.unused == INCREMENT - w.bill.spent
    assert d.bill.spent == Resources(api=0, drc=4, drc_started=4, drc_completed=4)
    assert d.unused == INCREMENT - d.bill.spent
    assert w.memory.visible_digest and d.memory.visible_digest
    assert w.memory.kind == d.memory.kind == "text"
    plan = json.loads((tmp_path / "fork" / "policy.json").read_bytes())
    assert plan["formal"] is True and plan["controlled"] is False
    assert plan["prefix"] == digest and plan["index_sha"] == index_sha
    assert plan["sessions"] == [w.session, d.session]
    assert json.loads(views.release.read_bytes())["formal"] is True
    assert json.loads(views.release.read_bytes())["controlled"] is False
    views.verify()
    with pytest.raises(FileExistsError):
        fork_formal_e2(ref, digest, index_sha, policy, FormalForkDrivers(wide=wide, drs=drs))
    original = d.index.read_bytes()
    d.index.write_bytes(b"changed")
    with pytest.raises(ValueError):
        d.verify()
    d.index.write_bytes(original)


def test_formal_fork_rejects_a_drs_index_for_another_prefix(tmp_path: Path) -> None:
    ref, digest, index_sha, parent, config = formal_prefix(tmp_path)

    def wide(prefix: Prefix, increment: Resources, out: Path) -> WideIncrement:
        result = run_wide(config.wide, ObjectStore(Path(prefix.state["memory"])),
                          policy=config.settlement, output=out,
                          expected_digest=config.recording_digest, workers=1)
        return WideIncrement(index=result.prefix.ref)

    def drs(prefix: Prefix, increment: Resources, out: Path) -> DrsIncrement:
        out.mkdir()
        fork_controlled(parent, out / "memory", config.settlement.registry)
        index = out / "index.json"
        index.write_bytes(json.dumps(dict(
            formal=True, controlled=False, pending="",
            prefix="0" * 64, index_sha=index_sha,
            spent=4, remaining=0, ledger=dict(spent=4, remaining=0),
            learn={}, receipt=None)).encode())
        return DrsIncrement(index=index)

    policy = FormalForkPolicy(tmp_path / "fork", INCREMENT, config.settlement)
    with pytest.raises(ValueError, match="paired"):
        fork_formal_e2(ref, digest, index_sha, policy, FormalForkDrivers(wide=wide, drs=drs))


def test_formal_fork_pins_the_wide_joint_index(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    import rsi_eda.evaluation.formal_branches as fb

    ref, digest, index_sha, parent, config = formal_prefix(tmp_path)
    seen: list[tuple[Path, str]] = []

    def drs(prefix: Prefix, increment: Resources, out: Path) -> DrsIncrement:
        out.mkdir()
        fork_controlled(parent, out / "memory", config.settlement.registry)
        index = out / "index.json"
        index.write_bytes(json.dumps(dict(
            formal=True, controlled=False, pending="",
            prefix=prefix.digest, index_sha=index_sha,
            spent=4, remaining=increment.drc - 4,
            ledger=dict(spent=4, remaining=increment.drc - 4),
            learn=dict(published=False), receipt=None)).encode())
        return DrsIncrement(index=index)

    def run(prefix: Prefix, increment: Resources, out: Path,
            restored: dict[str, Any]) -> tuple[WideIncrement, str]:
        result = run_wide(config.wide, ObjectStore(Path(prefix.state["memory"])),
                          policy=config.settlement, output=out,
                          expected_digest=config.recording_digest, workers=1)
        index = out / "index.json"
        index.write_bytes(b'{"fake": "joint"}')
        pin = sha256(index.read_bytes()).hexdigest()
        restored["prefix"] = result.prefix
        return WideIncrement(index=result.prefix.ref, evidence_sha=pin), pin

    def mismatch(prefix: Prefix, increment: Resources, out: Path) -> WideIncrement:
        increment_result, _ = run(prefix, increment, out, {})
        return WideIncrement(index=increment_result.index, evidence_sha="0" * 64)

    base = FormalForkPolicy(tmp_path / "mismatch", INCREMENT, config.settlement)
    with pytest.raises(ValueError, match="evidence pin differs"):
        fork_formal_e2(ref, digest, index_sha, base,
                       FormalForkDrivers(wide=mismatch, drs=drs))

    restored: dict[str, Any] = {}

    def restore(joint: Path, sha: str) -> Prefix:
        seen.append((joint, sha))
        prefix: Prefix = restored["prefix"]
        assert sha == sha256(joint.read_bytes()).hexdigest()
        return prefix

    def pinned(prefix: Prefix, increment: Resources, out: Path) -> WideIncrement:
        increment_result, _ = run(prefix, increment, out, restored)
        return increment_result

    monkeypatch.setattr(fb, "restore_joint", restore)
    policy = FormalForkPolicy(tmp_path / "pinned", INCREMENT, config.settlement)
    views = fork_formal_e2(ref, digest, index_sha, policy,
                           FormalForkDrivers(wide=pinned, drs=drs))
    assert views.wide.evidence_sha
    assert seen == [((tmp_path / "pinned" / "W" / "index.json").resolve(),
                     views.wide.evidence_sha)]
    views.verify()
    index = tmp_path / "pinned" / "W" / "index.json"
    original = index.read_bytes()
    index.write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence pin"):
        views.wide.verify()
    index.write_bytes(original)


def test_formal_drs_increment_maps_the_formal_run_result(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    import rsi_eda.evaluation.formal_branches as fb

    args: dict[str, Any] = dict(registration=None, design=cast(Any, None), booking=cast(Any, None),
                                manifest=None, policy=cast(Any, None), runtime=None,
                                ledger=cast(Any, None), output=tmp_path, freeze=cast(Any, None))
    index = tmp_path / "D" / "index.json"
    done = SimpleNamespace(index=index, planned=1, valid=1, stalled=0, invalid=0, reasons=())
    monkeypatch.setattr(fb, "run_formal_drs", lambda *a, **k: done)
    increment = fb.formal_drs_increment(cast(Any, None), **args)
    assert increment.index == index and not increment.stalled
    stalled = SimpleNamespace(index=index, planned=0, valid=0, stalled=1, invalid=0,
                              reasons=("no eligible claim",))
    monkeypatch.setattr(fb, "run_formal_drs", lambda *a, **k: stalled)
    increment = fb.formal_drs_increment(cast(Any, None), **args)
    assert increment.stalled == ("no eligible claim",)
    silent = SimpleNamespace(index=index, planned=0, valid=0, stalled=1, invalid=0, reasons=())
    monkeypatch.setattr(fb, "run_formal_drs", lambda *a, **k: silent)
    increment = fb.formal_drs_increment(cast(Any, None), **args)
    assert increment.stalled == ("no valid paired result",)


def test_formal_wide_increment_composes_launch_admit_dispatch_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    import rsi_eda.evaluation.formal_branches as fb
    from rsi_eda.wide.prefix import Prefix

    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "W"
    plan = object()
    calls: list[Any] = []

    def launch(jroot: Path, manifest: str, base: Any, registry: Any, audit: Any,
               service: Any, dispatch: Any) -> None:
        calls.append(("launch", jroot, manifest, base, registry, audit, service))
        dispatch(plan)

    def slots(p: Any) -> tuple[Any, Any]:
        calls.append(("slots", p))
        return "first", "second"

    def admit(p: Any, first: Any, second: Any, ledger: Any) -> tuple[str, ...]:
        calls.append(("admit", p, first, second, ledger))
        return ("trace-1", "trace-2")

    def approvals(p: Any, traces: Any, actor: Any, manifest: str) -> tuple[Any, ...]:
        calls.append(("approvals", p, traces, actor, manifest))
        return ("approval",)

    def dispatch_fn(p: Any, traces: Any, actor: Any, appr: Any, workers: int) -> tuple[()]:
        calls.append(("dispatch", p, traces, actor, appr, workers))
        return ()

    def close(p: Any, jroot: Path, manifest: str, output: Path) -> Prefix:
        calls.append(("close", p, jroot, manifest, output))
        output.mkdir()
        raw = b'{"prefix": true}'
        (output / "prefix.json").write_bytes(raw)
        (output / "index.json").write_bytes(b"index-bytes")
        return Prefix(output / "prefix.json", sha256(raw).hexdigest(), raw)

    monkeypatch.setattr(fb, "launch_joint_formal", launch)
    monkeypatch.setattr(fb, "admit_formal_slots", admit)
    monkeypatch.setattr(fb, "formal_wide_approvals", approvals)
    monkeypatch.setattr(fb, "dispatch_formal_wide", dispatch_fn)
    monkeypatch.setattr(fb, "close_formal_wide", close)
    increment = fb.formal_wide_increment(
        root, "9" * 64, cast(Any, "base"), cast(Any, "registry"), cast(Any, "audit"),
        cast(Any, "service"), slots, cast(Any, "actor"), cast(Any, "ledger"), out, 3)
    assert calls == [
        ("launch", root, "9" * 64, "base", "registry", "audit", "service"),
        ("slots", plan),
        ("admit", plan, "first", "second", "ledger"),
        ("approvals", plan, ("trace-1", "trace-2"), "actor", "9" * 64),
        ("dispatch", plan, ("trace-1", "trace-2"), "actor", ("approval",), 3),
        ("close", plan, root, "9" * 64, out),
    ]
    assert increment == WideIncrement(index=out / "prefix.json",
                                      evidence_sha=sha256(b"index-bytes").hexdigest())

    silent: list[Any] = []
    monkeypatch.setattr(fb, "launch_joint_formal",
                        lambda jroot, manifest, base, registry, audit, service, dispatch: silent.append(1))
    with pytest.raises(ValueError, match="did not dispatch"):
        fb.formal_wide_increment(
            root, "9" * 64, cast(Any, "base"), cast(Any, "registry"), cast(Any, "audit"),
            cast(Any, "service"), slots, cast(Any, "actor"), cast(Any, "ledger"),
            tmp_path / "never")
    assert silent == [1] and not (tmp_path / "never").exists()


def test_formal_drs_driver_binds_the_frozen_prefix_and_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    import rsi_eda.evaluation.formal_branches as fb
    from rsi_eda.drs.formal_source import FormalPrefix

    raw = json.dumps({"batches": [], "marker": 1}).encode()
    ref = tmp_path / "prefix.json"
    ref.write_bytes(raw)
    prefix = Prefix(ref, sha256(raw).hexdigest(), raw)
    formal = FormalPrefix(ref, tmp_path / "index.json", "a" * 64, prefix)
    seen: dict[str, Any] = {}

    def increment(p: Any, **kwargs: Any) -> Any:
        seen["prefix"] = p
        seen["kwargs"] = kwargs
        return fb.DrsIncrement(index=tmp_path / "D" / "index.json")

    monkeypatch.setattr(fb, "formal_drs_increment", increment)
    frozen: dict[str, Any] = dict(registration=None, design="design", booking="booking",
                                  manifest="manifest", policy="policy", runtime="runtime",
                                  ledger="ledger", freeze="freeze", learn="learn",
                                  validation=("case",), rescore="rescore", p09="plan",
                                  published=("pub",), touched=("touch",))
    drs = fb.formal_drs_driver(formal, **{k: cast(Any, v) for k, v in frozen.items()})
    out = tmp_path / "fork" / "D"
    result = drs(prefix, Resources(1), out)
    assert result.index == tmp_path / "D" / "index.json"
    assert seen["prefix"] is formal
    kwargs = seen["kwargs"]
    assert kwargs["output"] == out and kwargs["design"] == "design"
    assert kwargs["p09"] == "plan" and kwargs["rescore"] == "rescore"
    assert kwargs["published"] == ("pub",) and kwargs["touched"] == ("touch",)
    assert kwargs["validation"] == ("case",) and kwargs["learn"] == "learn"
    other = json.dumps({"batches": [], "marker": 2}).encode()
    with pytest.raises(ValueError, match="differs from the frozen P"):
        drs(Prefix(ref, sha256(other).hexdigest(), other), Resources(1), out)
