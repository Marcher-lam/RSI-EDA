"""Formal E13 learning-contact readers for the formal Wide prefix and DRS index.

The controlled E11 path recovers contacts from controlled proof records:
``initial-N.json`` scenes, proof GDS candidates and controlled DRS events.
The formal W99 prefix and formal DRS index keep physical originals instead:
per-revision ``sample.json`` files pinned by the joint run inventory, real
candidate GDS bytes, and formal DRS stage digests.  These readers rebuild the
same ``_Contacts`` records from the pinned formal originals so that
``e2._disclosure`` runs unchanged.
"""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.block.permissions import BlockPolicy, _official_constants
from rsi_eda.block.placement import EdgeRef
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.drs.validation import _recorded_scene
from rsi_eda.evaluation.e2 import _Contacts
from rsi_eda.evaluation.manifest import checked_path
from rsi_eda.memory.binding import bind
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.runtime.budget import Charge
from rsi_eda.synthetic.pair import Budget, Grant, Grid, Incidental
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Domain, Permissions, Provenance, Reference, Template, TemplateRef
from rsi_eda.wide.coverage import read_proof
from rsi_eda.wide.mechanism import DevelopmentRule, flat_gds
from rsi_eda.wide.mechanism_backend import box
from rsi_eda.wide.partition import Material, Registry, Use
from rsi_eda.wide.prefix import Prefix, restore_prefix
from rsi_eda.wide.run import inventory_of, restore_joint
from rsi_eda.wide.seeding import Sample, SeedTable
from rsi_eda.wide.signature import Goal, Scene, scene_signature
from rsi_eda.wide.transfer import (
    Binding, Copy, Hierarchy, Label, Member, describe, hierarchy_bytes, shift_edge,
)


def _grant(raw: dict[str, Any]) -> Grant:
    return Grant(owner=str(raw["owner"]), definition=str(raw["definition"]),
                 layer=raw["layer"], datatype=raw["datatype"], action=str(raw["action"]),
                 placements=tuple(str(p) for p in raw["placements"]))


def _budget(raw: dict[str, Any]) -> Budget:
    return Budget(max_actions=raw["max_actions"], max_drc=raw["max_drc"],
                  timeout_s=raw["timeout_s"])


def _template(raw: dict[str, Any]) -> TemplateRef:
    spec = raw["spec"]
    reference = spec["reference"]
    ref = None if reference is None else Reference(
        digest=str(reference["digest"]), actions=tuple(_grant(g) for g in reference["actions"]))
    return TemplateRef(
        spec=Template(
            name=str(spec["name"]), version=str(spec["version"]), kind=str(spec["kind"]),
            complexity=str(spec["complexity"]), solvability=str(spec["solvability"]),
            roles=tuple(str(r) for r in spec["roles"]),
            domains=tuple(Domain(name=str(d["name"]), lo=d["lo"], hi=d["hi"])
                          for d in spec["domains"]),
            actions=tuple(_grant(g) for g in spec["actions"]),
            grid=Grid(dbu_pm=spec["grid"]["dbu_pm"], step=spec["grid"]["step"],
                      origin_x=spec["grid"]["origin_x"], origin_y=spec["grid"]["origin_y"],
                      rounding=str(spec["grid"]["rounding"])),
            limits=_budget(spec["limits"]), reference=ref),
        source=Provenance(**raw["source"]), digest=str(raw["digest"]))


def _goal(raw: dict[str, Any]) -> Goal:
    incidental = tuple(
        Incidental(rule=str(i["rule"]), region=Rect(**i["region"]), min_count=i["min_count"],
                   max_count=i["max_count"], must_clear=bool(i["must_clear"]))
        for i in raw["allowed_incidental"])
    interval = raw["interval"]
    return Goal(
        rule=str(raw["rule"]), roles=tuple(str(r) for r in raw["roles"]),
        window=Rect(**raw["window"]),
        interval=None if interval is None else Interval(interval["lo"], interval["hi"]),
        axis=str(raw["axis"]), min_count=raw["min_count"], max_count=raw["max_count"],
        allowed_incidental=incidental, relation=str(raw["relation"]),
        tolerance_dbu=raw["tolerance_dbu"], expect=str(raw["expect"]),
        match_policy=str(raw["match_policy"]), completion=str(raw["completion"]),
        layer=raw["layer"], datatype=raw["datatype"])


def _hierarchy(raw: dict[str, Any]) -> Hierarchy:
    return Hierarchy(
        top=str(raw["top"]), dbu_pm=raw["dbu_pm"],
        members=tuple(Member(owner=str(m["owner"]), name=str(m["name"]), layer=m["layer"],
                             datatype=m["datatype"],
                             points=tuple((int(x), int(y)) for x, y in m["points"]))
                      for m in raw["members"]),
        copies=tuple(Copy(definition=str(c["definition"]), rotation=c["rotation"],
                          mirror=bool(c["mirror"]), dx=c["dx"], dy=c["dy"])
                     for c in raw["copies"]),
        labels=tuple(Label(owner=str(label["owner"]), layer=label["layer"],
                           datatype=label["datatype"], text=str(label["text"]),
                           x=label["x"], y=label["y"])
                     for label in raw["labels"]))


def _transfer_binding(raw: dict[str, Any]) -> Binding:
    """Rebuild the frozen transfer binding from its pinned admission proof."""
    policy_source = raw["policy_source"]
    if not isinstance(policy_source, str):
        raise ValueError("invalid formal transfer policy")
    parsed = _official_constants(policy_source)
    if parsed is None:
        raise ValueError("invalid formal transfer policy")
    locked, via_prefix = parsed
    policy = raw["policy"]
    if (policy.get("locked_layers") != str(locked) or policy.get("via_prefix") != via_prefix):
        raise ValueError("formal transfer policy differs from its source")
    permissions = raw["permissions"]
    seeds = raw["seeds"]
    registry = raw["registry"]
    return Binding(
        template=_template(raw["template"]),
        permissions=Permissions(
            development=tuple(Provenance(**p) for p in permissions["development"]),
            grants=tuple(_grant(g) for g in permissions["grants"]),
            limits=_budget(permissions["limits"])),
        seeds=SeedTable(
            root=seeds["root"], sampler_version=str(seeds["sampler_version"]),
            batch_id=str(seeds["batch_id"]),
            rows=tuple(Sample(task_id=str(r["task_id"]), revision=r["revision"],
                              purpose=str(r["purpose"]), seed=r["seed"])
                       for r in seeds["rows"]),
            algorithm=str(seeds["algorithm"])),
        registry=Registry(
            GridPolicy(**registry["grid"]), str(registry["version"]), registry["near_dbu"],
            tuple(Provenance(**p) for p in registry["sources"]),
            tuple(str(c) for c in registry["contacts"]),
            tuple(Use(purpose=str(u["purpose"]), split=str(u["split"]),
                      input_digest=str(u["input_digest"]),
                      original_digest=str(u["original_digest"]))
                  for u in registry["uses"])),
        charge=Charge(**raw["charge"]),
        out=Path(str(raw["out"])),
        material=_hierarchy(raw["material"]),
        edge=EdgeRef(**raw["edge"]),
        goal=_goal(raw["goal"]),
        rule=DevelopmentRule(**raw["rule"]),
        policy=BlockPolicy(locked_layers=locked, via_prefix=via_prefix,
                           pin_datatype=policy["pin_datatype"]),
        policy_source=policy_source,
        fixed=tuple(str(f) for f in raw["fixed"]),
        cache=None,
    )


def _edited(scene: Scene, doc: dict[str, Any], binding: dict[str, Any],
            action: dict[str, Any], gds: bytes) -> Scene:
    """Replay one registered formal edit and check its physical candidate bytes."""
    role, kind, delta = action.get("role"), action.get("kind"), action.get("delta")
    if not isinstance(role, str) or type(delta) is not int or not delta:
        raise ValueError("unauthorized formal edit")
    if "edge" in binding:
        # Transfer edits shift one registered hierarchy edge; the scene is a
        # projection of the shifted hierarchy (see wide.transfer_backend).
        if kind not in ("move_left", "move_right"):
            raise ValueError("unauthorized formal edit")
        frozen = _transfer_binding(binding)
        material = _hierarchy(doc["material"])
        if describe(material, frozen) != scene:
            raise ValueError("changed Wide contact")
        target = next((f for f in scene.features if f.role == role), None)
        if target is None:
            raise ValueError("unknown formal edit role")
        rect = box(target)
        x = rect.x0 if kind == "move_left" else rect.x1
        edge = EdgeRef(target.layer, target.datatype, "x", x, rect.y0, rect.y1)
        candidate, affected = shift_edge(material, edge, delta, frozen)
        if role not in affected:
            raise ValueError("unbound formal transfer edit")
        edited = describe(candidate, frozen)
        if hierarchy_bytes(candidate) != gds:
            raise ValueError("candidate geometry differs")
        return edited
    if "moving" in binding:
        # Mechanism edits move the registered role's outline (see
        # wide.mechanism_backend._move); the candidate GDS is flat.
        if kind not in ("translate_x", "move_left", "move_right"):
            raise ValueError("unauthorized formal edit")
        target = next((f for f in reversed(scene.features) if f.role == role), None)
        if target is None:
            raise ValueError("unknown formal edit role")
        b = box(target)
        if kind == "translate_x":
            new = Rect(b.x0 + delta, b.y0, b.x1 + delta, b.y1)
        elif kind == "move_left":
            new = Rect(b.x0 + delta, b.y0, b.x1, b.y1)
        else:
            new = Rect(b.x0, b.y0, b.x1 + delta, b.y1)
        points = ((new.x0, new.y0), (new.x1, new.y0), (new.x1, new.y1), (new.x0, new.y1))
        edited = replace(scene, features=tuple(
            replace(f, points=points) if f.role == role else f for f in scene.features))
        if flat_gds(str(binding["material"]["top"]), edited) != gds:
            raise ValueError("candidate geometry differs")
        return edited
    raise ValueError("unknown formal edit backend")


def _provenance(task_id: str, purpose: str, scene: Scene) -> Provenance:
    return Provenance(task_id, purpose, canonical_digest(scene), "development", "offline")


def _inventory_digest(inventory: dict[str, str], name: str, label: str) -> str:
    value = inventory.get(name)
    if not isinstance(value, str):
        raise ValueError(f"missing {label}")
    return value


def _read_wide(route: str, state: dict[str, Any], root: Path,
               inventory: dict[str, str]) -> _Contacts:
    """Recover every formal Wide learning contact from pinned state and originals."""
    batches = state["batches"]
    key = next((s["key"] for b in batches for s in b["samples"]), None)
    if not isinstance(key, dict):
        raise ValueError("missing formal Wide samples")
    grid = GridPolicy(**key["grid"])
    version = str(key["version"])
    materials: list[Material] = []
    touched: set[str] = set()
    for batch in batches:
        actual = []
        for pick, task in zip(batch["plan"]["selected"], batch["tasks"], strict=True):
            seed = pick["seed"]
            path = Path(task["archive"]["path"])
            digest = state["evidence"].get(str(path))
            if not isinstance(digest, str) or task["archive"]["digest"] != digest:
                raise ValueError("unbound development task")
            row = json.loads(read_proof(path, digest))
            if (not isinstance(row, dict) or row.get("task_id") != task["task_id"]
                    or seed["task_id"] != task["task_id"]):
                raise ValueError("unbound development task")
            artifacts = row["artifacts"]
            touched.update((seed["purpose"], task["task_id"], digest, *artifacts.values()))
            steps = row["steps"]
            state_steps = task["steps"]
            if not isinstance(steps, list) or not steps or len(steps) != len(state_steps):
                raise ValueError("unbound development attempt")
            try:
                side_rel = path.parent.parent.relative_to(root)
            except ValueError as exc:
                raise ValueError("unbound Wide contact") from exc
            last_scene: Scene | None = None
            last_doc: dict[str, Any] = {}
            last_raw: dict[str, Any] = {}
            for raw, step in zip(steps, state_steps, strict=True):
                if (raw["revision"] != step["revision"] or raw["signature"] != step["signature"]
                        or raw["result"]["status"] != step["status"]
                        or raw["charges"] != step["charges"]):
                    raise ValueError("unbound development attempt")
                touched.update((raw["signature"], raw["input_digest"]))
                for charge in raw["charges"]:
                    item = charge.get("input_digest")
                    if isinstance(item, str) and item:
                        touched.add(item)
                revision, attempt = raw["revision"], raw["attempt_id"]
                sample_rel = str(side_rel / f"v{revision}" / "sample.json")
                doc = json.loads(read_proof(root / sample_rel,
                                            _inventory_digest(inventory, sample_rel,
                                                              "unbound Wide contact")))
                placement = doc["placement"]
                if (placement["sample"]["scene"] != doc["initial"]
                        or placement["split"] != "development"
                        or placement["allowed"] is not True
                        or placement["key"]["digest"] != raw["signature"]
                        or placement["key"]["grid"] != key["grid"]
                        or placement["key"]["version"] != version
                        or placement["sample"]["input_digest"] != raw["input_digest"]):
                    raise ValueError("unbound Wide contact")
                scene = _recorded_scene(doc["initial"])
                if scene_signature(scene, grid, version).digest != raw["signature"]:
                    raise ValueError("changed Wide contact")
                stage = str(side_rel / f"v{revision}" / f"attempt-{attempt}" / "initial")
                if (inventory.get(stage + "/layout.gds") != raw["result"]["gds_sha256"]
                        or inventory.get(stage + "/report.json") != raw["result"]["report_sha256"]):
                    raise ValueError("missing initial layout")
                if raw["result"]["status"] != "ADMITTED":
                    materials.append(Material(
                        _provenance(task["task_id"], seed["purpose"], scene),
                        scene, raw["input_digest"], 0))
                last_scene, last_doc, last_raw = scene, doc, raw
            assert last_scene is not None
            admission_rel = str(
                side_rel / f'admission-v{last_raw["revision"]}-t{last_raw["attempt_id"]}.json')
            admission_digest = artifacts.get(str(root / admission_rel))
            if (not isinstance(admission_digest, str)
                    or state["evidence"].get(str(root / admission_rel)) != admission_digest
                    or inventory.get(admission_rel) != admission_digest):
                raise ValueError("unbound Wide admission")
            admission = json.loads(read_proof(root / admission_rel, admission_digest))
            admitted = last_raw["result"]["status"] == "ADMITTED"
            if (admission.get("plan") != batch["plan"] or admission.get("steps") != steps
                    or admission.get("slot", {}).get("pick") != pick
                    or admitted != ("ready" in admission)):
                raise ValueError("unbound development history")
            binding = admission["slot"]["binding"]
            if admitted:
                placed = admission["ready"]["sample"]["placement"]
                if (placed["split"] != "development" or placed["family_id"] != task["family"]
                        or placed["key"]["digest"] != last_raw["signature"]):
                    raise ValueError("unbound development material")
                actual.append(dict(placed, task_id=task["task_id"]))
                sample = placed["sample"]
                sample_scene = _recorded_scene(sample["scene"])
                placed_grid = GridPolicy(**placed["key"]["grid"])
                signature = scene_signature(sample_scene, placed_grid, placed["key"]["version"])
                if canonical_digest(signature) != canonical_digest(placed["key"]):
                    raise ValueError("changed development geometry")
                scene_digest = canonical_digest(sample_scene)
                source = (Provenance(**sample["source"]) if "source" in sample
                          else Provenance(task["task_id"], task["family"], scene_digest,
                                          "development", "offline"))
                touched.update((scene_digest, source.source, source.family_id,
                                source.material_digest))
                materials.append(Material(source, sample_scene,
                                          sample.get("input_digest", scene_digest), 0))
            trial = row.get("candidate")
            if trial:
                action = row["action"]
                gds_path = Path(trial["gds"])
                gds_digest = trial["gds_sha256"]
                try:
                    gds_rel = str(gds_path.relative_to(root))
                except ValueError as exc:
                    raise ValueError("unbound Wide candidate") from exc
                if (action["parent"] != last_raw["result"]["gds_sha256"]
                        or action["number"] != 1
                        or artifacts.get(str(gds_path)) != gds_digest
                        or state["evidence"].get(str(gds_path)) != gds_digest
                        or inventory.get(gds_rel) != gds_digest):
                    raise ValueError("unbound Wide candidate")
                gds = read_proof(gds_path, gds_digest)
                candidate_scene = _edited(last_scene, last_doc, binding, action, gds)
                touched.add(scene_signature(candidate_scene, grid, version).digest)
                materials.append(Material(
                    _provenance(task["task_id"], seed["purpose"], candidate_scene),
                    candidate_scene, gds_digest, 0))
        if actual != batch["samples"]:
            raise ValueError("changed development samples")
    return _Contacts(route, tuple(materials), frozenset(touched))


def _published_extras(storage: Path) -> dict[str, str]:
    """Verify the two post-seal branch files published beside a Wide prefix."""
    branch = storage / "branch.json"
    views = storage / "memory" / "views"
    if (branch.is_symlink() or not branch.is_file() or branch.stat().st_nlink != 1
            or views.is_symlink() or not views.is_dir()):
        raise ValueError("joint evidence changed")
    files = sorted(views.iterdir())
    if len(files) != 1 or not files[0].name.endswith(".json"):
        raise ValueError("joint evidence changed")
    view = files[0]
    if view.is_symlink() or not view.is_file() or view.stat().st_nlink != 1:
        raise ValueError("joint evidence changed")
    try:
        record = json.loads(branch.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("joint evidence changed") from exc
    if (not isinstance(record, list) or len(record) != 9
            or record[1] != str(storage / "memory")
            or not isinstance(record[2], dict)
            or record[6] != str(storage / "prefix.json")):
        raise ValueError("joint evidence changed")
    memory = record[2]
    view_id, view_sha = memory.get("view_id"), memory.get("view_digest")
    if (not isinstance(view_id, str) or not isinstance(view_sha, str)
            or view.name != f"{view_id}.json"
            or sha256(view.read_bytes()).hexdigest() != view_sha):
        raise ValueError("joint evidence changed")
    return {"branch.json": sha256(branch.read_bytes()).hexdigest(),
            f"memory/views/{view.name}": view_sha}


def _restore_published(index: Path, raw: bytes, index_sha: str) -> Prefix:
    """Reopen a Wide joint index after the fork published its branch artifacts."""
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("joint evidence changed") from exc
    storage = index.parent
    if (not isinstance(data, dict) or data.get("version") != 1
            or data.get("prefix") != str(storage / "prefix.json")):
        raise ValueError("joint evidence changed")
    outputs = data.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("joint evidence changed")
    try:
        observed = inventory_of(storage)
        extras = _published_extras(storage)
    except (OSError, ValueError) as exc:
        raise ValueError("joint evidence changed") from exc
    if observed != dict(outputs, **{"index.json": index_sha}, **extras):
        raise ValueError("joint evidence changed")
    prefix = restore_prefix(checked_path(storage / "prefix.json"), str(data.get("digest", "")))
    bound = bind(prefix.binding(FactRegistry({}, frozenset())),
                 ObjectStore(storage / "memory"), None)
    if (bound.status != "LOADED" or bound.commit_id != prefix.state["commit"]
            or bound.snapshot_sha256 != prefix.state["snapshot"]["sha256"]
            or prefix.state["memory"] != str(storage / "memory")):
        raise ValueError("cannot restore joint snapshot")
    return prefix


def formal_wide_contacts(route: str, index: Path, index_sha: str) -> _Contacts:
    """Read every formal Wide learning contact from its pinned joint index."""
    index = checked_path(index)
    if index.name != "index.json":
        raise ValueError("formal Wide evidence requires the joint index")
    raw = index.read_bytes()
    if sha256(raw).hexdigest() != index_sha:
        raise ValueError("formal Wide evidence differs from its pin")
    try:
        prefix = restore_joint(index, index_sha)
    except ValueError:
        prefix = _restore_published(index, raw, index_sha)
    data = json.loads(raw)
    root = checked_path(Path(data["root"]))
    inventory = data["inventory"]
    if (not isinstance(inventory, dict)
            or not all(isinstance(k, str) and isinstance(v, str)
                       for k, v in inventory.items())):
        raise ValueError("invalid formal Wide inventory")
    return _read_wide(route, prefix.state, root, inventory)


def _add(target: set[str], value: object) -> None:
    if isinstance(value, str) and value:
        target.add(value)


def _add_all(target: set[str], value: object) -> None:
    if isinstance(value, (list, tuple)):
        for item in value:
            _add(target, item)


def formal_paired_contacts(index: Path, digest: str, *, prefix: str,
                           index_sha: str) -> tuple[_Contacts, _Contacts]:
    """Read the formal DRS learning contacts from the pinned formal DRS index.

    Formal DRS runs operate on registered real blocks rather than synthetic
    scenes, so its contacts carry no scene samples; every recorded digest
    (claim evidence, booking inputs, stage layouts/reports, artifacts and
    pair identities) is disclosed instead.  The independent P09 validation
    digests are returned as the held-out acceptance contact.
    """
    index = checked_path(index)
    raw = index.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("paired evidence differs from its pin")
    pair = json.loads(raw)
    if (not isinstance(pair, dict) or pair.get("formal") is not True
            or pair.get("controlled") is not False):
        raise ValueError("not a formal paired index")
    if (pair.get("pending") or pair.get("prefix") != prefix
            or pair.get("index_sha") != index_sha):
        raise ValueError("pending or unbound paired evidence")
    touched: set[str] = set()
    held: set[str] = set()
    selection = pair.get("selection")
    selection = selection if isinstance(selection, dict) else {}
    claim = selection.get("claim")
    if isinstance(claim, dict):
        _add(touched, claim.get("rule_bundle"))
        source = claim.get("source")
        if isinstance(source, dict):
            _add(touched, source.get("input_digest"))
        evidence = claim.get("evidence")
        if isinstance(evidence, list):
            for item in evidence:
                if isinstance(item, dict):
                    _add(touched, item.get("sha256"))
        binding = claim.get("prefix")
        if isinstance(binding, dict):
            for field in ("digest", "index_sha", "commit", "snapshot"):
                _add(touched, binding.get(field))
    for field in ("prefix_digest", "index_sha", "commit", "snapshot"):
        _add(touched, selection.get(field))
    booking = pair.get("booking")
    if isinstance(booking, dict):
        _add_all(touched, booking.get("inputs"))
        for field in ("manifest", "base_commit", "base_snapshot"):
            _add(touched, booking.get(field))
    design = pair.get("design")
    if isinstance(design, dict):
        _add(touched, design.get("rule_bundle"))
    manifest = pair.get("manifest")
    if isinstance(manifest, dict):
        for field in ("digest", "index_sha", "prefix_digest", "registration_sha256"):
            _add(touched, manifest.get(field))
    freeze = pair.get("freeze")
    if isinstance(freeze, dict):
        for field in ("manifest_digest", "registration_sha256", "prefix_digest",
                      "index_sha", "commit", "p09_evidence"):
            _add(touched, freeze.get(field))
    stages = pair.get("stages")
    if isinstance(stages, dict):
        for side in ("C", "T"):
            entry = stages.get(side)
            if not isinstance(entry, dict):
                continue
            for stage in ("initial", "final"):
                block = entry.get(stage)
                if not isinstance(block, dict):
                    continue
                for field in ("gds_sha256", "report_digest", "action_digest", "rule_bundle"):
                    _add(touched, block.get(field))
    p09 = pair.get("p09")
    if isinstance(p09, dict):
        for field in ("evidence", "evidence_digest", "cases_digest", "plan_digest",
                      "permits_digest", "scope_digest", "query_digest", "rescore_audit"):
            _add(held, p09.get(field))
        _add_all(touched, p09.get("touched_identities"))
    artifacts = pair.get("artifacts")
    if isinstance(artifacts, dict):
        for value in artifacts.values():
            _add(touched, value)
    ledger = pair.get("ledger")
    if isinstance(ledger, dict):
        _add(touched, ledger.get("registration"))
        for field in ("pairs", "published"):
            rows = ledger.get(field)
            if isinstance(rows, dict):
                for value in rows.values():
                    _add(touched, value)
        rows = ledger.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    _add(touched, row.get("identity"))
    return (_Contacts("DRS", (), frozenset(touched)),
            _Contacts("validation", (), frozenset(held), "acceptance"))
