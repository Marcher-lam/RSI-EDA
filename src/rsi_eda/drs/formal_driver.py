"""Offline G07 formal P99 driver framework: freeze, check, preview, gated execute.

This is an evidence-root tool, not a portable runner. No real tool is started.
``--freeze`` writes a deterministic request bound to one accepted P prefix, a
frozen claim registration (possibly empty -> STALLED), a frozen manifest tool
allowlist, budget, time limits, operator, exclusive output, digest-pinned
adapter material files and clearly marked pending approval templates.
``--check``/``--preview`` recompute every binding, re-read every frozen
material file and manifest/template byte and refuse any drift. ``--execute``
requires two signed originals plus an explicitly injected ToolGateway or
FormalRuntime; the CLI never injects one and therefore fails closed before
creating any formal output. STALLED requests (no registered claim, empty
permits) are recorded for the record only and are always refused by execute.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from rsi_eda.block.assets import (
    BLOCK_MATERIALS,
    COMMON_DEPENDENCIES,
    Asset,
    AssetSet,
)
from rsi_eda.block.environment import Installation
from rsi_eda.core.geometry import Interval
from rsi_eda.drs.formal_adapter import (
    AdapterGrant,
    AdapterMaterials,
    FormalAdapter,
    MaterialFile,
    ToolGateway,
)
from rsi_eda.drs.formal_booking import FormalLedger
from rsi_eda.drs.formal_model import (
    ClaimRegistration,
    FormalDesign,
    FormalFreeze,
    FormalManifest,
    FormalPolicy,
    PairBooking,
    freeze_manifest,
    is_digest,
)
from rsi_eda.drs import formal_real
from rsi_eda.drs.formal_run import run_formal_drs
from rsi_eda.drs.formal_runtime import BOUNDARIES, FormalRuntime
from rsi_eda.drs.formal_settlement import FormalLearn
from rsi_eda.drs.formal_source import (
    FormalPrefix,
    load_claim_registration,
    load_formal_prefix,
    prefix_claim_facts,
    registration_digest,
    select_formal_claim,
)
from rsi_eda.drs.formal_validation import (
    FormalP09Plan,
    FormalRetrievalQuery,
    FormalSnapshotPin,
    MemoryFormalRetrieval,
    formal_scope,
)
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.revision import FactRegistry, FactSpec

PENDING_STATUS = "PENDING_USER_AND_S0_APPROVALS"
_HEADER = re.compile(
    r"\[([^\]\n]+)\]\(codex://threads/([A-Za-z0-9_-]+)\) · [A-Za-z0-9_-]+ · [A-Za-z0-9_-]+")
_TEMPLATES = ("approval-template.user.md", "approval-template.user.json",
              "approval-template.s0.md", "approval-template.s0.json")
_ASSET_NAMES = frozenset(BLOCK_MATERIALS) | frozenset(COMMON_DEPENDENCIES)
_RESERVED_THREADS = frozenset({"USER_THREAD_ID", "S0_THREAD_ID"})
_MIN_GRANT = 8


def _plain(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise ValueError(f"unsupported driver value: {type(value).__name__}")


def _encode(value: object) -> bytes:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def _sha_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _keys(value: object, keys: set[str], label: str) -> dict[str, Any]:
    _require(isinstance(value, dict) and set(value) == keys, f"invalid {label} fields")
    assert isinstance(value, dict)
    return {str(k): v for k, v in value.items()}


def _str(value: object, label: str) -> str:
    _require(isinstance(value, str), f"invalid {label}")
    assert isinstance(value, str)
    return value


def _text(value: object, label: str) -> str:
    text = _str(value, label)
    _require(bool(text.strip()), f"missing {label}")
    return text


def _int(value: object, label: str) -> int:
    _require(type(value) is int, f"invalid {label}")
    assert type(value) is int
    return value


def _bool(value: object, label: str) -> bool:
    _require(type(value) is bool, f"invalid {label}")
    assert type(value) is bool
    return value


def _str_list(value: object, label: str) -> tuple[str, ...]:
    _require(isinstance(value, list), f"invalid {label}")
    assert isinstance(value, list)
    return tuple(_str(item, label) for item in value)


def _pair_text(value: object, label: str) -> tuple[str, str]:
    _require(isinstance(value, list) and len(value) == 2, f"invalid {label}")
    assert isinstance(value, list)
    return (_str(value[0], label), _str(value[1], label))


def _pair_int(value: object, label: str) -> tuple[int, int]:
    _require(isinstance(value, list) and len(value) == 2, f"invalid {label}")
    assert isinstance(value, list)
    return (_int(value[0], label), _int(value[1], label))


def _installation(value: object) -> Installation:
    data = _keys(value, {"image_tag", "image_digest", "klayout_version", "python_version",
                         "dependencies", "benchmark_arg", "mounted_root",
                         "fixed_deck_sha256", "read_only", "network_disabled"},
                 "expected installation")
    raw_deps = data["dependencies"]
    _require(isinstance(raw_deps, list), "invalid installation dependencies")
    assert isinstance(raw_deps, list)
    deps: list[tuple[str, str]] = []
    for item in raw_deps:
        pair = _pair_text(item, "dependency")
        deps.append((pair[0], pair[1]))
    mounted_raw = data["mounted_root"]
    mounted: str | None = None
    if mounted_raw is not None:
        mounted = _str(mounted_raw, "mounted root")
    return Installation(
        image_tag=_text(data["image_tag"], "image tag"),
        image_digest=_str(data["image_digest"], "image digest"),
        klayout_version=_text(data["klayout_version"], "klayout version"),
        python_version=_text(data["python_version"], "python version"),
        dependencies=tuple(deps),
        benchmark_arg=_text(data["benchmark_arg"], "benchmark arg"),
        mounted_root=mounted,
        fixed_deck_sha256=_str(data["fixed_deck_sha256"], "deck digest"),
        read_only=_bool(data["read_only"], "read_only flag"),
        network_disabled=_bool(data["network_disabled"], "network_disabled flag"))


def _design(value: object) -> FormalDesign:
    optional = {"target_rule", "window", "physical_relation", "topology",
                "exclusive_lower"}
    data = _keys(value, {"pair_id", "metric", "metrics", "variable", "fixed", "actions",
                         "rule_bundle", "initial", "derived", "action_map", "criteria",
                         "measure", "scope", "unit", "tolerance", "expected",
                         "budget_drc"} | optional, "design")
    scope = _keys(data["scope"], {"lo", "hi"}, "design scope")
    window_raw = data.get("window")
    window: tuple[int, int, int, int] | None = None
    if window_raw is not None:
        _require(isinstance(window_raw, list) and len(window_raw) == 4,
                 "invalid design window")
        assert isinstance(window_raw, list)
        window = (_int(window_raw[0], "window x0"),
                  _int(window_raw[1], "window y0"),
                  _int(window_raw[2], "window x1"),
                  _int(window_raw[3], "window y1"))
    target_rule = _str(data.get("target_rule", ""), "target rule")
    if target_rule and not target_rule.strip():
        raise ValueError("invalid target rule")
    action_map_raw = data["action_map"]
    _require(isinstance(action_map_raw, list), "invalid action map")
    assert isinstance(action_map_raw, list)
    action_map: list[tuple[str, str]] = []
    for item in action_map_raw:
        action_map.append(_pair_text(item, "action map"))
    design = FormalDesign(
        pair_id=_text(data["pair_id"], "pair id"),
        metric=_text(data["metric"], "metric"),
        metrics=_str_list(data["metrics"], "metrics"),
        variable=_text(data["variable"], "variable"),
        fixed=_str_list(data["fixed"], "fixed"),
        actions=_str_list(data["actions"], "actions"),
        rule_bundle=_text(data["rule_bundle"], "rule bundle"),
        initial=_pair_text(data["initial"], "initial"),
        derived=_str_list(data["derived"], "derived"),
        action_map=tuple(action_map),
        criteria=_text(data["criteria"], "criteria"),
        measure=_pair_int(data["measure"], "measure"),
        scope=Interval(_int(scope["lo"], "scope lo"), _int(scope["hi"], "scope hi")),
        unit=_text(data["unit"], "unit"),
        tolerance=_int(data["tolerance"], "tolerance"),
        expected=_pair_text(data["expected"], "expected"),
        budget_drc=_int(data["budget_drc"], "design budget"),
        target_rule=target_rule, window=window,
        physical_relation=_text(data.get("physical_relation", "spacing"),
                                "physical relation"),
        topology=_text(data.get("topology", "via"), "topology"),
        exclusive_lower=_bool(data.get("exclusive_lower", False),
                              "exclusive lower"))
    design.validate()
    return design


def _policy(value: object) -> FormalPolicy:
    data = _keys(value, {"required_drc", "max_repeats", "allow_add", "learn_refuted",
                         "retries", "rebuilds"}, "policy")
    policy = FormalPolicy(
        required_drc=_int(data["required_drc"], "required drc"),
        retries=_int(data["retries"], "retries"),
        rebuilds=_int(data["rebuilds"], "rebuilds"),
        allow_add=_bool(data["allow_add"], "allow_add"),
        learn_refuted=_bool(data["learn_refuted"], "learn_refuted"),
        max_repeats=_int(data["max_repeats"], "max_repeats"))
    policy.validate()
    return policy


def _permits(value: object) -> tuple[LearningPermit, ...]:
    _require(isinstance(value, list), "permits must be a list")
    assert isinstance(value, list)
    out: list[LearningPermit] = []
    for item in value:
        data = _keys(item, {"seal_id", "purposes", "async_transfer"}, "permit")
        purposes = data["purposes"]
        _require(isinstance(purposes, list) and bool(purposes), "invalid permit purposes")
        assert isinstance(purposes, list)
        out.append(LearningPermit(
            _text(data["seal_id"], "permit seal"),
            tuple(_text(x, "permit purpose") for x in purposes),
            _bool(data["async_transfer"], "permit async transfer")))
    return tuple(out)


class Driver:
    """One formal P99 evidence root with offline freeze/check/preview."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.config_path = self.root / "driver" / "config.json"
        self.pending = self.root / "pending"
        self.request_path = self.pending / "request.json"
        self.manifest_path = self.pending / "manifest.json"

    def config(self) -> dict[str, Any]:
        raw = self.config_path.read_bytes()
        value = json.loads(raw)
        _require(isinstance(value, dict), "invalid driver config")
        return {str(k): v for k, v in value.items()}

    def _root_path(self, value: object, roots: list[Path], label: str) -> Path:
        raw = _text(value, label)
        path = Path(raw)
        _require(path.is_absolute(), f"{label} must be absolute")
        _require(path.resolve() == path, f"{label} must be a resolved path")
        _require(any(path == root or path.is_relative_to(root) for root in roots),
                 f"{label} outside allowed roots")
        return path

    def _file_path(self, value: object, roots: list[Path], label: str) -> Path:
        path = self._root_path(value, roots, label)
        _require(path.is_file() and not path.is_symlink(), f"{label} missing")
        return path

    def _build(self) -> tuple[dict[str, Any], dict[str, Any], FormalPrefix,
                              ClaimRegistration, FormalDesign, PairBooking,
                              FormalPolicy, FormalManifest, FormalFreeze, list[Path]]:
        cfg = self.config()
        base_keys = {"scope", "operator", "prefix", "claim_registration",
                     "authorization", "tools", "permits", "policy", "budget",
                     "time_limits", "design", "booking", "output",
                     "allowed_roots", "adapter"}
        _require(set(cfg) in (base_keys, base_keys | {"p09"}),
                 "invalid driver config keys")
        scope = _text(cfg["scope"], "scope")
        operator = _text(cfg["operator"], "operator")
        _require(operator == "S0-acceptance-executor/" + scope, "operator mismatch")
        tools_raw = cfg["tools"]
        _require(isinstance(tools_raw, list) and all(isinstance(t, str) and t.strip()
                                                     for t in tools_raw),
                 "invalid tools")
        assert isinstance(tools_raw, list)
        tools = tuple(_text(t, "tool") for t in tools_raw)
        _require(len(set(tools)) == len(tools), "duplicate tools")
        _require(set(BOUNDARIES) <= set(tools), "tools must cover all formal boundaries")
        authorization = _text(cfg["authorization"], "authorization")
        prefix_cfg = _keys(cfg["prefix"], {"path", "digest", "index_sha"}, "prefix")
        prefix_ref = Path(_text(prefix_cfg["path"], "prefix path"))
        _require(prefix_ref.is_absolute(), "prefix path must be absolute")
        prefix = load_formal_prefix(prefix_ref, _str(prefix_cfg["digest"], "prefix digest"),
                                    _str(prefix_cfg["index_sha"], "prefix index sha"))
        state = prefix.prefix.state
        design = _design(cfg["design"])
        policy = _policy(cfg["policy"])
        permits = _permits(cfg["permits"])
        roots_cfg = cfg["allowed_roots"]
        _require(isinstance(roots_cfg, list) and bool(roots_cfg), "missing allowed roots")
        assert isinstance(roots_cfg, list)
        roots: list[Path] = []
        for item in roots_cfg:
            path = Path(_text(item, "allowed root"))
            if not path.is_absolute():
                path = self.root / path
            resolved = path.resolve()
            _require(resolved.is_dir(), "allowed root missing")
            roots.append(resolved)
        output_rel = _text(cfg["output"], "output")
        _require(".." not in Path(output_rel).parts
                 and not Path(output_rel).is_absolute(), "output must stay under root")
        output = (self.root / output_rel).resolve()
        _require(any(output.is_relative_to(r) for r in roots),
                 "output outside allowed roots")
        _require(not output.exists(), "formal output already exists")
        registration_cfg = _str(cfg["claim_registration"], "claim registration")
        reg_path: Path | None = None
        reg_sha = ""
        if registration_cfg:
            reg_path = Path(registration_cfg)
            if not reg_path.is_absolute():
                reg_path = self.root / "driver" / reg_path
            _require(reg_path.is_file() and not reg_path.is_symlink(),
                     "missing claim registration")
            reg_sha = _sha_bytes(reg_path.read_bytes())
            registration = load_claim_registration(reg_path, prefix, policy,
                                                   expected_sha256=reg_sha)
        else:
            registration = ClaimRegistration(1, ())
        reg_digest = registration_digest(registration)
        manifest = freeze_manifest(authorization, tools, prefix.prefix.digest,
                                   prefix.index_sha, reg_digest)
        if registration.claims:
            _require(bool(permits), "selected claims need approved permits")
        else:
            _require(not permits, "stalled request must not carry permits")
        freeze_permits = permits if registration.claims else ()
        p09_cfg = cfg.get("p09")
        p09_doc: dict[str, Any] | None = None
        p09_evidence = ""
        if p09_cfg is not None:
            p09_data = _keys(p09_cfg, {"cases_file", "touched_families",
                                       "touched_identities", "published"},
                             "p09")
            cases_rel = _text(p09_data["cases_file"], "p09 cases file")
            cases_path = Path(cases_rel)
            if not cases_path.is_absolute():
                cases_path = self.root / "driver" / cases_path
            _require(cases_path.is_file() and not cases_path.is_symlink(),
                     "missing p09 cases file")
            cases_bytes = cases_path.read_bytes()
            p09_evidence = _sha_bytes(cases_bytes)
            try:
                cases_raw = json.loads(cases_bytes)
            except ValueError as exc:
                raise ValueError("invalid p09 cases JSON") from exc
            _require(isinstance(cases_raw, list), "invalid p09 cases document")
            assert isinstance(cases_raw, list)
            formal_real.independent_cases_from_doc(
                cases_raw, reg_digest, p09_evidence)
            families_raw = p09_data["touched_families"]
            identities_raw = p09_data["touched_identities"]
            published_raw = p09_data["published"]
            _require(isinstance(families_raw, list)
                     and isinstance(identities_raw, list)
                     and isinstance(published_raw, list),
                     "invalid p09 lists")
            assert isinstance(families_raw, list)
            assert isinstance(identities_raw, list)
            assert isinstance(published_raw, list)
            touched_families = tuple(_text(x, "p09 touched family")
                                     for x in families_raw)
            touched_identities = tuple(_text(x, "p09 touched identity")
                                       for x in identities_raw)
            published = tuple(_text(x, "p09 published") for x in published_raw)
            _require(bool(touched_families), "p09 touched families required")
            p09_doc = {
                "cases_file": {"path": str(cases_path.resolve()),
                               "sha256": p09_evidence},
                "touched_families": list(touched_families),
                "touched_identities": list(touched_identities),
                "published": list(published),
                "post_publish": True,
            }
        freeze = FormalFreeze(
            prefix_digest=prefix.prefix.digest, index_sha=prefix.index_sha,
            commit=str(state["commit"]), snapshot=str(state["snapshot"]["sha256"]),
            registration_sha256=reg_digest, manifest_digest=manifest.digest,
            permits=freeze_permits, authorization=authorization,
            p09_evidence=p09_evidence)
        if registration.claims:
            freeze.validate()
        selection = select_formal_claim(prefix, registration, policy, design,
                                        permits=freeze.permits if registration.claims
                                        else None,
                                        authorization=authorization
                                        if registration.claims else None)
        if p09_doc is not None:
            _require(selection.status == "SELECTED",
                     "p09 plan requires a selected claim")
        budget_keys = {"drc", "api", "program", "preview", "measure",
                       "sanity", "time_seconds"}
        extra_budget = {"calibration_drc", "containers", "model_calls", "learn_g3"}
        budget_raw = cfg["budget"]
        _require(isinstance(budget_raw, dict), "invalid budget")
        assert isinstance(budget_raw, dict)
        _require(set(budget_raw) == budget_keys
                 or set(budget_raw) == budget_keys | extra_budget,
                 "invalid budget keys")
        budget = {str(k): v for k, v in budget_raw.items()}
        for key, item in budget.items():
            _require(_int(item, f"budget {key}") >= 0, "invalid budget")
        _require(budget["drc"] == policy.required_drc, "budget drc rule mismatch")
        limits = _keys(cfg["time_limits"], {"prepare_seconds", "service_seconds",
                                            "claim_to_terminal_seconds"}, "time limits")
        for key, item in limits.items():
            _require(_int(item, f"time limit {key}") > 0, "invalid time limit")
        _require(limits["claim_to_terminal_seconds"] > limits["service_seconds"],
                 "time limits out of order")
        adapter = cfg["adapter"]
        if adapter is not None:
            adapter = self._adapter_doc(adapter, roots)
        booking_cfg = _keys(cfg["booking"], {"pair_id", "claim_id", "block", "inputs",
                                             "required_drc", "repeat", "seed"}, "booking")
        inputs_raw = booking_cfg["inputs"]
        _require(isinstance(inputs_raw, list), "invalid booking inputs")
        assert isinstance(inputs_raw, list)
        booking = PairBooking(
            pair_id=_text(booking_cfg["pair_id"], "booking pair id"),
            claim_id=_text(booking_cfg["claim_id"], "booking claim id"),
            base_commit=str(state["commit"]),
            base_snapshot=str(state["snapshot"]["sha256"]),
            block=_text(booking_cfg["block"], "booking block"),
            inputs=tuple(_text(x, "booking input") for x in inputs_raw),
            required_drc=_int(booking_cfg["required_drc"], "booking required drc"),
            repeat=_int(booking_cfg["repeat"], "booking repeat"),
            seed=_int(booking_cfg["seed"], "booking seed"),
            manifest=manifest.digest, output=str(output))
        booking.validate()
        _require(booking.required_drc == policy.required_drc, "booking drc rule mismatch")
        _require(design.pair_id == booking.pair_id, "design pair differs from booking pair")
        if selection.status == "SELECTED":
            _require(selection.claim is not None
                     and selection.claim.claim_id == booking.claim_id,
                     "booking claim differs from selected claim")
            if isinstance(adapter, dict):
                assert selection.claim is not None
                t_gds = _str(adapter["gds"]["T"]["sha256"], "T gds digest")
                _require(selection.claim.source.input_digest == t_gds,
                         "claim source input digest differs from T GDS")
                _require(t_gds in booking.inputs,
                         "booking inputs missing T GDS digest")
                for side in ("C", "T"):
                    for label in ("gds", "scripts"):
                        digest = _str(adapter[label][side]["sha256"],
                                      f"{label} {side} digest")
                        _require(digest in booking.inputs,
                                 f"booking inputs missing {label} {side} digest")
        request: dict[str, Any] = {
            "format": 1, "scope": scope, "operator": operator,
            "attempts": 1, "retry": 0, "approved": False,
            "status": PENDING_STATUS,
            "prefix": {"path": str(prefix_ref.resolve()),
                       "digest": prefix.prefix.digest, "index_sha": prefix.index_sha,
                       "commit": str(state["commit"]),
                       "snapshot": str(state["snapshot"]["sha256"])},
            "claim_registration": {
                "path": str(reg_path.resolve()) if reg_path is not None else "",
                "sha256": reg_sha, "digest": reg_digest,
                "claims": len(registration.claims),
                "claim_status": selection.status,
                "missing": list(selection.missing),
                "rejected": [[cid, reason] for cid, reason in selection.rejected],
                "prefix_facts": prefix_claim_facts(prefix),
            },
            "manifest": _plain(manifest),
            "freeze": _plain(freeze),
            "policy": _plain(policy),
            "tools": list(tools), "authorization": authorization,
            "permits": _plain(permits),
            "budget": dict(budget), "time_limits": dict(limits),
            "design": _plain(design), "booking": _plain(booking),
            "output": str(output), "allowed_roots": [str(r) for r in roots],
            "adapter": adapter, "p09": p09_doc,
            "approval_templates": [f"pending/{name}" for name in _TEMPLATES],
        }
        return (request, {"config": cfg, "prefix_ref": prefix_ref, "reg_path": reg_path,
                          "reg_sha": reg_sha, "output": output}, prefix, registration,
                design, booking, policy, manifest, freeze, roots)

    def _adapter_doc(self, value: object, roots: list[Path]) -> dict[str, Any]:
        base_keys = {"assets", "expected_install", "scripts", "gds", "reports",
                     "case", "workdir", "targets"}
        _require(isinstance(value, dict) and set(value) in (
            base_keys, base_keys | {"dynamic_reports"}), "invalid adapter fields")
        assert isinstance(value, dict)
        data = {str(k): v for k, v in value.items()}
        dynamic = _bool(data.get("dynamic_reports", False), "dynamic reports")
        assets_cfg = _keys(data["assets"], {"root", "case", "entries", "missing"},
                           "adapter assets")
        assets_root = self._root_path(assets_cfg["root"], roots, "adapter assets root")
        _require(assets_root.is_dir(), "adapter assets root missing")
        assets_case = _text(assets_cfg["case"], "adapter assets case")
        case = _text(data["case"], "adapter case")
        _require(case == assets_case, "adapter case differs from assets case")
        missing_raw = assets_cfg["missing"]
        _require(isinstance(missing_raw, list), "invalid adapter missing assets")
        assert isinstance(missing_raw, list)
        for item in missing_raw:
            _str(item, "missing asset")
        entries_cfg = assets_cfg["entries"]
        _require(isinstance(entries_cfg, dict), "invalid adapter assets")
        assert isinstance(entries_cfg, dict)
        entries: dict[str, dict[str, str]] = {}
        for name, item in entries_cfg.items():
            _require(isinstance(name, str) and isinstance(item, dict)
                     and set(item) == {"path", "sha256"}, "invalid adapter asset")
            assert isinstance(item, dict)
            path = self._file_path(item["path"], roots, f"adapter asset {name}")
            declared = _str(item["sha256"], "asset digest")
            _require(is_digest(declared), "invalid adapter asset digest")
            actual = _sha_bytes(path.read_bytes())
            _require(actual == declared, f"adapter asset digest mismatch: {name}")
            entries[str(name)] = {"path": str(path), "sha256": actual}
        _require(set(entries) == set(_ASSET_NAMES), "adapter assets incomplete")
        _require(not missing_raw, "adapter assets missing")
        expected = _installation(data["expected_install"])
        _require(expected.fixed_deck_sha256 == entries["deck"]["sha256"],
                 "adapter deck digest mismatch")
        tables: dict[str, dict[str, dict[str, str]]] = {}
        for label in ("scripts", "gds", "reports"):
            table = data[label]
            _require(isinstance(table, dict) and set(table) == {"C", "T"},
                     f"invalid adapter {label}")
            assert isinstance(table, dict)
            resolved: dict[str, dict[str, str]] = {}
            for side in ("C", "T"):
                if label == "reports" and dynamic:
                    raw_item = table[side]
                    if isinstance(raw_item, dict):
                        item = _keys(raw_item, {"path", "sha256"}
                                     if "sha256" in raw_item else {"path"},
                                     "adapter dynamic report")
                        _require(item.get("sha256", "") == "",
                                 "dynamic report digest must not be prefilled")
                        path_text = _text(item["path"], "adapter dynamic report")
                    else:
                        path_text = _text(raw_item, "adapter dynamic report")
                    path = self._root_path(path_text, roots,
                                           f"adapter dynamic report {side}")
                    _require(not path.is_symlink() and path.parent.is_dir()
                             and not path.exists(),
                             "adapter dynamic report destination must not exist")
                    resolved[side] = {"path": str(path), "sha256": ""}
                else:
                    path = self._file_path(table[side], roots,
                                           f"adapter {label} {side}")
                    resolved[side] = {"path": str(path),
                                      "sha256": _sha_bytes(path.read_bytes())}
            tables[label] = resolved
        workdir = self._root_path(data["workdir"], roots, "adapter workdir")
        _require(not workdir.exists() or workdir.is_dir(),
                 "adapter workdir must be a directory")
        targets_raw = data["targets"]
        _require(isinstance(targets_raw, list), "invalid adapter targets")
        assert isinstance(targets_raw, list)
        targets: list[list[str]] = []
        for item in targets_raw:
            _require(isinstance(item, list) and len(item) == 2, "invalid target")
            assert isinstance(item, list)
            targets.append([_text(item[0], "target rule"), _text(item[1], "target key")])
        return {
            "assets": {"root": str(assets_root), "case": assets_case,
                       "entries": entries, "missing": []},
            "expected_install": _plain(expected),
            "scripts": tables["scripts"], "gds": tables["gds"],
            "reports": tables["reports"], "case": case, "workdir": str(workdir),
            "targets": targets, "dynamic_reports": dynamic,
        }

    def _manifest_row(self, request: dict[str, Any], request_sha: str) -> dict[str, Any]:
        reg = request["claim_registration"]
        return {
            "format": 1, "scope": request["scope"], "status": PENDING_STATUS,
            "request_sha256": request_sha,
            "prefix_digest": request["prefix"]["digest"],
            "index_sha": request["prefix"]["index_sha"],
            "registration_digest": reg["digest"],
            "registration_sha256": reg["sha256"],
            "manifest_digest": request["manifest"]["digest"],
            "claim_status": reg["claim_status"],
            "missing": reg["missing"],
            "approvals_present": False, "formal_output_created": False,
            "required_signers": ["user", "s0"],
            "approval_templates": request["approval_templates"],
        }

    def _templates(self, request_sha: str, request: dict[str, Any]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for role in ("user", "s0"):
            label = role.upper()
            body = (
                f"[PENDING {label} APPROVAL TEMPLATE - NOT AN APPROVAL]"
                f"(codex://threads/{label}_THREAD_ID) · TEMPLATE · TEMPLATE\n\n"
                f"role={role} scope={request['scope']} request={request_sha} "
                f"operator={request['operator']} attempts=1 retry=0\n\n"
                "Template only; no execution authority. Replace this placeholder "
                "with the signer's own excerpt.\n")
            out[f"approval-template.{role}.md"] = body.encode()
            row = {"approved": False, "pending": True, "role": role,
                   "scope": request["scope"], "operator": request["operator"],
                   "request_sha256": request_sha,
                   "decision": "pending_template_not_an_approval"}
            out[f"approval-template.{role}.json"] = (_encode(row) + b"\n")
        return out

    def freeze(self) -> dict[str, Any]:
        (request, extra, prefix, registration, design, booking, policy, manifest,
         freeze, roots) = self._build()
        self.pending.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.request_path.exists() or self.manifest_path.exists():
            raise ValueError("driver already frozen")
        raw = _encode(request)
        request_sha = _sha_bytes(raw)
        with self.request_path.open("xb") as stream:
            stream.write(raw)
        templates = self._templates(request_sha, request)
        for name, data in templates.items():
            with (self.pending / name).open("xb") as stream:
                stream.write(data)
        row = self._manifest_row(request, request_sha)
        with self.manifest_path.open("xb") as stream:
            stream.write(_encode(row) + b"\n")
        return row

    def check(self) -> dict[str, Any]:
        _require(self.request_path.is_file() and not self.request_path.is_symlink(),
                 "missing frozen request")
        _require(self.manifest_path.is_file() and not self.manifest_path.is_symlink(),
                 "missing frozen manifest")
        raw = self.request_path.read_bytes()
        stored = json.loads(raw)
        _require(isinstance(stored, dict), "invalid frozen request")
        expected, extra, prefix, _, design, booking, policy, manifest, freeze, roots = \
            self._build()
        _require(raw == _encode(expected), "frozen request differs from current binding")
        request_sha = _sha_bytes(raw)
        manifest_raw = self.manifest_path.read_bytes()
        expected_row = self._manifest_row(expected, request_sha)
        _require(manifest_raw == _encode(expected_row) + b"\n",
                 "frozen manifest differs from current binding")
        templates = self._templates(request_sha, expected)
        for name, data in templates.items():
            path = self.pending / name
            _require(path.is_file() and not path.is_symlink(),
                     "missing approval template")
            _require(path.read_bytes() == data, "approval template differs")
        _require(stored.get("approved") is False and stored.get("attempts") == 1
                 and stored.get("retry") == 0, "not a pending single attempt")
        _require(not extra["output"].exists(), "formal output directory already exists")
        _require(not any((self.root / name).exists() for name in
                         ("formal-" + str(stored["scope"]),
                          "supervisor-" + str(stored["scope"]),
                          "results-" + str(stored["scope"]),
                          "terminal-" + str(stored["scope"]) + ".json")),
                 "formal run artifacts exist")
        return {
            "scope": stored["scope"], "operator": stored["operator"],
            "request_sha256": request_sha,
            "prefix_digest": prefix.prefix.digest, "index_sha": prefix.index_sha,
            "registration_digest": stored["claim_registration"]["digest"],
            "manifest_digest": manifest.digest,
            "claim_status": stored["claim_registration"]["claim_status"],
            "missing": stored["claim_registration"]["missing"],
            "approved": False,
        }

    def preview(self) -> dict[str, Any]:
        return self.check()

    def verify_approvals(self, user_path: Path, s0_path: Path, request_path: Path
                         ) -> dict[str, Any]:
        _require(request_path.resolve() == self.request_path,
                 "request differs from frozen request")
        raw = self.request_path.read_bytes()
        request_sha = _sha_bytes(raw)
        request = json.loads(raw)
        _require(isinstance(request, dict), "invalid frozen request")
        refs: dict[str, dict[str, Any]] = {}
        sources: set[str] = set()
        for role, path in (("user", user_path), ("s0", s0_path)):
            path = path.resolve()
            _require(path.suffix == ".json" and path.is_file() and not path.is_symlink(),
                     "approval must be a JSON file")
            row = json.loads(path.read_bytes())
            _require(isinstance(row, dict), "invalid approval file")
            md = path.with_suffix(".md").read_bytes()
            try:
                text = md.decode()
            except UnicodeDecodeError as exc:
                raise ValueError("approval statement is not UTF-8") from exc
            header, sep, body = text.partition("\n\n")
            _require(sep == "\n\n", "invalid approval statement")
            match = _HEADER.fullmatch(header)
            _require(match is not None, "invalid approval origin")
            assert match is not None
            source = match.group(2)
            _require(source not in _RESERVED_THREADS, "placeholder approval source")
            _require(source not in sources, "shared approval source")
            sources.add(source)
            _require(row.get("approved") is True and row.get("pending") is False
                     and row.get("decision") == "approve_execution"
                     and row.get("role") == role
                     and row.get("scope") == request["scope"]
                     and row.get("operator") == request["operator"]
                     and row.get("request_sha256") == request_sha
                     and type(row.get("attempts")) is int and row.get("attempts") == 1
                     and type(row.get("retry")) is int and row.get("retry") == 0
                     and row.get("source") == source
                     and row.get("statement_sha256") == _sha_bytes(md),
                     "invalid approval attestation")
            grant = row.get("grant")
            _require(isinstance(grant, str), "missing approval excerpt")
            assert isinstance(grant, str)
            excerpt = grant.strip()
            lines = [line.strip() for line in body.splitlines() if line.strip()]
            _require(len(excerpt) >= _MIN_GRANT and excerpt in lines,
                     "missing approval excerpt")
            _require(request_sha in body and str(request["scope"]) in body,
                     "approval not bound to request")
            refs[role] = row
        return refs

    def _objects(self, request: dict[str, Any]
                 ) -> tuple[FormalPrefix, ClaimRegistration, FormalDesign,
                            PairBooking, FormalPolicy, FormalManifest, FormalFreeze,
                            list[Path]]:
        prefix_cfg = _keys(request["prefix"], {"path", "digest", "index_sha", "commit",
                                               "snapshot"}, "request prefix")
        prefix = load_formal_prefix(Path(_text(prefix_cfg["path"], "prefix path")),
                                    _str(prefix_cfg["digest"], "prefix digest"),
                                    _str(prefix_cfg["index_sha"], "prefix index sha"))
        policy = _policy(request["policy"])
        registration_doc = _keys(request["claim_registration"],
                                 {"path", "sha256", "digest", "claims", "claim_status",
                                  "missing", "rejected", "prefix_facts"},
                                 "claim registration")
        reg_path = _str(registration_doc["path"], "registration path")
        if reg_path:
            path = Path(reg_path)
            reg_sha = _str(registration_doc["sha256"], "registration sha")
            _require(path.is_file() and not path.is_symlink()
                     and _sha_bytes(path.read_bytes()) == reg_sha,
                     "claim registration changed")
            registration = load_claim_registration(path, prefix, policy,
                                                   expected_sha256=reg_sha)
        else:
            registration = ClaimRegistration(1, ())
        design = _design(request["design"])
        booking_doc = _keys(request["booking"],
                            {"pair_id", "claim_id", "base_commit", "base_snapshot",
                             "block", "inputs", "required_drc", "repeat", "seed",
                             "manifest", "output"}, "booking")
        inputs_raw = booking_doc["inputs"]
        _require(isinstance(inputs_raw, list), "invalid booking inputs")
        assert isinstance(inputs_raw, list)
        booking = PairBooking(
            pair_id=_text(booking_doc["pair_id"], "booking pair id"),
            claim_id=_text(booking_doc["claim_id"], "booking claim id"),
            base_commit=_text(booking_doc["base_commit"], "base commit"),
            base_snapshot=_text(booking_doc["base_snapshot"], "base snapshot"),
            block=_text(booking_doc["block"], "booking block"),
            inputs=tuple(_text(x, "booking input") for x in inputs_raw),
            required_drc=_int(booking_doc["required_drc"], "booking required drc"),
            repeat=_int(booking_doc["repeat"], "booking repeat"),
            seed=_int(booking_doc["seed"], "booking seed"),
            manifest=_str(booking_doc["manifest"], "booking manifest"),
            output=_str(booking_doc["output"], "booking output"))
        booking.validate()
        manifest_doc = _keys(request["manifest"],
                             {"authorization", "tools", "prefix_digest", "index_sha",
                              "registration_sha256", "digest"}, "manifest")
        manifest = FormalManifest(
            authorization=_text(manifest_doc["authorization"], "manifest authorization"),
            tools=_str_list(manifest_doc["tools"], "manifest tools"),
            prefix_digest=_str(manifest_doc["prefix_digest"], "prefix digest"),
            index_sha=_str(manifest_doc["index_sha"], "index sha"),
            registration_sha256=_str(manifest_doc["registration_sha256"],
                                     "registration sha"),
            digest=_str(manifest_doc["digest"], "manifest digest"))
        manifest.verify()
        freeze_doc = _keys(request["freeze"],
                           {"prefix_digest", "index_sha", "commit", "snapshot",
                            "registration_sha256", "manifest_digest", "permits",
                            "authorization", "p09_evidence"}, "freeze")
        p09_evidence = freeze_doc["p09_evidence"]
        _require(isinstance(p09_evidence, str)
                 and (p09_evidence == "" or is_digest(p09_evidence)),
                 "invalid freeze p09 evidence")
        freeze = FormalFreeze(
            prefix_digest=_str(freeze_doc["prefix_digest"], "freeze prefix digest"),
            index_sha=_str(freeze_doc["index_sha"], "freeze index sha"),
            commit=_text(freeze_doc["commit"], "freeze commit"),
            snapshot=_text(freeze_doc["snapshot"], "freeze snapshot"),
            registration_sha256=_str(freeze_doc["registration_sha256"],
                                     "freeze registration sha"),
            manifest_digest=_str(freeze_doc["manifest_digest"], "freeze manifest"),
            permits=_permits(freeze_doc["permits"]),
            authorization=_text(freeze_doc["authorization"], "freeze authorization"),
            p09_evidence=str(p09_evidence))
        if registration.claims:
            freeze.validate()
        roots_raw = request["allowed_roots"]
        _require(isinstance(roots_raw, list), "invalid allowed roots")
        assert isinstance(roots_raw, list)
        roots = [Path(_text(root, "allowed root")) for root in roots_raw]
        return prefix, registration, design, booking, policy, manifest, freeze, roots

    def execute(self, request_path: Path, user_path: Path, s0_path: Path, *,
                gateway: ToolGateway | None = None,
                runtime: FormalRuntime | None = None,
                learn: FormalLearn | None = None) -> Any:
        """Execute the single frozen attempt with an explicitly injected gateway/runtime."""
        summary = self.check()
        if summary["claim_status"] == "STALLED":
            raise PermissionError(
                "frozen request is STALLED; no execution is authorized")
        self.verify_approvals(user_path, s0_path, request_path)
        if gateway is None and runtime is None:
            raise PermissionError(
                "explicit ToolGateway or FormalRuntime injection required; "
                "real tools are not available offline")
        raw = self.request_path.read_bytes()
        request = json.loads(raw)
        _require(isinstance(request, dict), "invalid frozen request")
        (prefix, registration, design, booking, policy, manifest, freeze,
         roots) = self._objects(request)
        _require(not Path(booking.output).exists(), "formal output exists")
        if runtime is None:
            assert gateway is not None
            adapter_doc = request.get("adapter")
            if not isinstance(adapter_doc, dict):
                raise PermissionError("missing frozen adapter materials")
            materials = self._materials_from(adapter_doc, roots)
            adapter: FormalRuntime = FormalAdapter(
                gateway, AdapterGrant(manifest, str(request["authorization"]),
                                      tuple(roots)), materials)
        else:
            adapter = runtime
        budget = request["budget"]
        _require(isinstance(budget, dict), "invalid budget")
        assert isinstance(budget, dict)
        account = FormalLedger(_int(budget["drc"], "budget drc"))
        p09 = self._p09_plan(request, prefix, registration, design, freeze)
        p09_doc = request.get("p09")
        touched: tuple[str, ...] = ()
        published: tuple[str, ...] = ()
        if isinstance(p09_doc, dict):
            touched = tuple(_text(x, "p09 touched family")
                            for x in cast(list[object], p09_doc["touched_families"]))
            published = tuple(_text(x, "p09 published")
                              for x in cast(list[object], p09_doc["published"]))
        result = run_formal_drs(
            prefix, registration, design, booking, manifest, policy, adapter,
            account, Path(booking.output), freeze=freeze, learn=learn, p09=p09,
            touched=touched, published=published)
        return {"summary": summary, "result": result}

    def _p09_plan(self, request: dict[str, Any], prefix: FormalPrefix,
                  registration: ClaimRegistration, design: FormalDesign,
                  freeze: FormalFreeze) -> FormalP09Plan | None:
        p09_doc = request.get("p09")
        if p09_doc is None:
            return None
        data = _keys(p09_doc, {"cases_file", "touched_families",
                               "touched_identities", "published",
                               "post_publish"}, "p09")
        cases_doc = _keys(data["cases_file"], {"path", "sha256"}, "p09 cases")
        cases_path = self._file_path(cases_doc["path"],
                                     [self.root], "p09 cases file")
        cases_bytes = cases_path.read_bytes()
        digest = _str(cases_doc["sha256"], "p09 cases digest")
        _require(_sha_bytes(cases_bytes) == digest, "p09 cases file changed")
        if _bool(data["post_publish"], "p09 post publish") is not True:
            raise ValueError("p09 post_publish must be true")
        if len(registration.claims) != 1:
            raise ValueError("p09 plan requires one selected claim")
        claim = registration.claims[0]
        reg_digest = registration_digest(registration)
        try:
            raw_cases = json.loads(cases_bytes)
        except ValueError as exc:
            raise ValueError("invalid p09 cases JSON") from exc
        _require(isinstance(raw_cases, list), "invalid p09 cases document")
        assert isinstance(raw_cases, list)
        cases = formal_real.independent_cases_from_doc(
            raw_cases, reg_digest, digest)
        state = prefix.prefix.state
        source_memory = Path(str(state["memory"]))
        from rsi_eda.memory.history import read_pointer
        from rsi_eda.memory.objects import ObjectStore

        old_pointer = read_pointer(ObjectStore(source_memory))
        registry = FactRegistry(
            facts={design.variable: FactSpec(
                design.variable, "int", design.unit,
                ("gte", "gt", "lte"), "measure", "target")},
            rule_bundles=frozenset({design.rule_bundle}))
        old_pin = FormalSnapshotPin(
            source_memory.resolve(), old_pointer.commit_id,
            old_pointer.snapshot_id, old_pointer.sha256, registry)
        output = Path(str(request["output"]))
        new_pin = FormalSnapshotPin(
            (output / "memory").resolve(), "", "", "", registry)
        touched_identities = tuple(
            _text(x, "p09 touched identity")
            for x in cast(list[object], data["touched_identities"]))
        return FormalP09Plan(
            scope=formal_scope(claim, design),
            query=FormalRetrievalQuery(old_pin, new_pin),
            retrieval=MemoryFormalRetrieval(), cases=cases,
            frozen_evidence=freeze.p09_evidence,
            touched_identities=touched_identities, permits=freeze.permits,
            post_publish=True)

    def _materials_from(self, doc: dict[str, Any], roots: list[Path]) -> AdapterMaterials:
        base_keys = {"assets", "expected_install", "scripts", "gds", "reports",
                     "case", "workdir", "targets"}
        _require(set(doc) in (base_keys, base_keys | {"dynamic_reports"}),
                 "invalid adapter fields")
        node = _keys(doc, set(doc), "adapter")
        dynamic = _bool(node.get("dynamic_reports", False), "dynamic reports")
        assets_doc = _keys(node["assets"], {"root", "case", "entries", "missing"},
                           "adapter assets")
        entries_doc = assets_doc["entries"]
        _require(isinstance(entries_doc, dict), "invalid adapter assets")
        assert isinstance(entries_doc, dict)
        entries: dict[str, Asset] = {}
        for name, item in entries_doc.items():
            data = _keys(item, {"path", "sha256"}, "adapter asset")
            path = self._file_path(data["path"], roots, f"adapter asset {name}")
            digest = _str(data["sha256"], "asset digest")
            _require(is_digest(digest), "invalid adapter asset digest")
            _require(_sha_bytes(path.read_bytes()) == digest,
                     f"adapter asset digest mismatch: {name}")
            entries[str(name)] = Asset(str(name), path, digest)
        missing_raw = assets_doc["missing"]
        _require(isinstance(missing_raw, list), "invalid adapter missing assets")
        assert isinstance(missing_raw, list)
        assets = AssetSet(
            self._root_path(assets_doc["root"], roots, "adapter assets root"),
            _text(assets_doc["case"], "adapter assets case"), entries,
            tuple(_str(x, "missing asset") for x in missing_raw))

        def material(label: str, side: str) -> MaterialFile:
            table = node[label]
            _require(isinstance(table, dict) and side in table,
                     f"invalid adapter {label}")
            assert isinstance(table, dict)
            item = _keys(table[side], {"path", "sha256"}, f"adapter {label}")
            path = self._file_path(item["path"], roots, f"adapter {label} {side}")
            digest = _str(item["sha256"], f"{label} digest")
            _require(is_digest(digest), f"invalid {label} digest")
            _require(_sha_bytes(path.read_bytes()) == digest,
                     f"{label} digest mismatch")
            return MaterialFile(path, digest)

        scripts = {side: material("scripts", side) for side in ("C", "T")}
        gds = {side: material("gds", side) for side in ("C", "T")}
        if dynamic:
            report_table = node["reports"]
            _require(isinstance(report_table, dict), "invalid adapter reports")
            assert isinstance(report_table, dict)
            reports_dyn: dict[str, MaterialFile] = {}
            for side in ("C", "T"):
                item = _keys(report_table[side], {"path", "sha256"},
                             "adapter dynamic report")
                _require(_str(item["sha256"], "dynamic report digest") == "",
                         "dynamic report digest must not be prefilled")
                path = self._root_path(item["path"], roots,
                                       f"adapter dynamic report {side}")
                _require(not path.is_symlink() and path.parent.is_dir(),
                         "adapter dynamic report invalid")
                reports_dyn[side] = MaterialFile(path, "")
            reports = reports_dyn
        else:
            reports = {side: material("reports", side) for side in ("C", "T")}
        expected = _installation(node["expected_install"])
        targets_raw = node["targets"]
        _require(isinstance(targets_raw, list), "invalid adapter targets")
        assert isinstance(targets_raw, list)
        targets: list[tuple[str, str]] = []
        for item in targets_raw:
            _require(isinstance(item, list) and len(item) == 2, "invalid target")
            assert isinstance(item, list)
            targets.append((_text(item[0], "target rule"), _text(item[1], "target key")))
        workdir = self._root_path(node["workdir"], roots, "adapter workdir")
        return AdapterMaterials(
            assets=assets, expected_install=expected, scripts=scripts, gds=gds,
            reports=reports, case=_text(node["case"], "adapter case"),
            workdir=workdir, targets=tuple(targets), dynamic_reports=dynamic)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G07 formal P99 offline driver")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--approved", nargs=2, metavar=("USER", "S0"), default=None)
    parser.add_argument("--request", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    root = args.root if args.root is not None else Path(__file__).resolve().parent.parent
    driver = Driver(root)
    if args.freeze:
        print(json.dumps(driver.freeze(), sort_keys=True, ensure_ascii=False))
        return 0
    if args.check:
        print(json.dumps(driver.check(), sort_keys=True, ensure_ascii=False))
        return 0
    if args.preview:
        print(json.dumps(driver.preview(), sort_keys=True, ensure_ascii=False))
        return 0
    if args.approved is not None:
        if args.request is None:
            raise SystemExit("--approved requires --request")
        refs = driver.verify_approvals(Path(args.approved[0]), Path(args.approved[1]),
                                       args.request)
        print(json.dumps({"approved_request": _sha_bytes(driver.request_path.read_bytes()),
                          "signers": sorted(refs)}, sort_keys=True))
        if args.execute:
            driver.execute(args.request, Path(args.approved[0]),
                           Path(args.approved[1]), gateway=None, runtime=None)
        return 0
    if args.execute:
        raise SystemExit("--execute requires --approved USER S0 --request REQUEST")
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
