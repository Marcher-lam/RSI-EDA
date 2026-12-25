"""Ordered G1 admission. Revisions and explicit technical retries use separate identities."""
import json
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g1 import Admission, Scenario, admit_initial
from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger
from rsi_eda.synthetic.pair import Target
from rsi_eda.wide.partition import Material, place_family
from rsi_eda.wide.signature import Feature, Scene, scene_signature
from rsi_eda.wide.seeding import Slot as SeedSlot, assign
from rsi_eda.wide.transfer_backend import TransferEnvironment, open_transfer
from rsi_eda.wide import mechanism, transfer
from rsi_eda.wide.allocation import BatchPlan, Funds, Pick
from rsi_eda.wide.mechanism_backend import Environment, Parent, _evidence, open_mechanism


@dataclass(frozen=True)
class Slot:
    pick: Pick
    binding: mechanism.Binding | transfer.Binding
    bounds: Rect
    max_delta: int
    endpoints: tuple[Endpoint, ...]
    via_links: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = ()
    technical_retries: int = 0


@dataclass(frozen=True)
class Initial:
    sample: mechanism.ResolvedScene | transfer.ResolvedScene
    parent: Parent
    env: Environment
    binding: mechanism.Binding | transfer.Binding


@dataclass(frozen=True)
class Step:
    revision: int
    attempt_id: int
    parent_revision: int | None
    previous_failure: str
    parameters: tuple[tuple[str, int], ...]
    signature: str
    input_digest: str
    cost: Funds
    result: Admission
    charges: tuple[Charge, ...] = ()


@dataclass(frozen=True)
class AdmissionTrace:
    slot: Slot
    steps: tuple[Step, ...]
    ready: Initial | None
    plan: BatchPlan
    pending: tuple[mechanism.Binding | transfer.Binding,
                   mechanism.ResolvedScene | transfer.ResolvedScene] | None = None

    @property
    def result(self) -> Admission:
        return self.steps[-1].result


def _archive(trace: AdmissionTrace) -> tuple[Path, bytes]:
    def frozen(b: mechanism.Binding | transfer.Binding) -> mechanism.Binding | transfer.Binding:
        # The registry grows as later siblings are sampled. Seal its policy, not its queue.
        return replace(b, registry=replace(b.registry))

    last = trace.steps[-1]
    slot = trace.slot
    path = slot.binding.out / f"admission-v{last.revision}-t{last.attempt_id}.json"
    data = {
        "slot": asdict(replace(slot, binding=frozen(slot.binding))),
        "plan": asdict(trace.plan), "steps": [asdict(s) for s in trace.steps],
    }
    if trace.pending:
        binding, sample = trace.pending
        data.update(pending={"binding": asdict(frozen(binding)), "sample": asdict(sample)})
    if trace.ready:
        ready = trace.ready
        data.update(ready={"binding": asdict(frozen(ready.binding)), "sample": asdict(ready.sample),
                           "parent": asdict(ready.parent),
                           "environment": {f.name: getattr(ready.env, f.name) for f in fields(ready.env)
                                           if f.name != "ledger"}})
    return path, json.dumps(data, sort_keys=True, default=str).encode()


def _seal(trace: AdmissionTrace) -> AdmissionTrace:
    path, body = _archive(trace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(body)
    return trace


def verify_trace(trace: AdmissionTrace) -> None:
    path, body = _archive(trace)
    if path.is_symlink() or path.read_bytes() != body:
        raise ValueError("frozen admission changed")


def _preview(binding: mechanism.Binding | transfer.Binding, delta: int) -> Material:
    """Resolve only the W03 key inputs. W05 and W06 both check baselines before W04."""
    source = binding.template.source
    if isinstance(binding, transfer.Binding):
        shifted, _ = transfer.shift_edge(binding.material, binding.edge, delta, binding)
        return Material(source, transfer.describe(shifted, binding), shifted.digest, 1)
    spec = binding.template.spec
    unit = spec.grid.dbu_pm
    features = []
    for plate in binding.material.plates:
        r = plate.pm
        if any(v % unit for v in (r.x0, r.y0, r.x1, r.y1)):
            raise ValueError("material coordinate not exact in DBU")
        dx = delta if plate.role == binding.moving else 0
        x, u, y, v = r.x0 // unit + dx, r.x1 // unit + dx, r.y0 // unit, r.y1 // unit
        points = ((x, y), (u, y), (u, v), (x, v))
        actions = tuple(g.action for g in spec.actions if plate.role in g.placements)
        features.append(Feature(plate.role, plate.role, plate.net, plate.layer, plate.datatype,
                                points, actions=actions, protected=not actions))
    scene = Scene(binding.rule.digest, unit, tuple(features), (binding.goal,),
                  edit_step=spec.grid.step, max_actions=spec.limits.max_actions)
    data = json.dumps((binding.template.digest, asdict(scene)), sort_keys=True, separators=(",", ":"))
    return Material(source, scene, sha256(data.encode()).hexdigest(), 1)


def _inspect(slot: Slot, binding: mechanism.Binding | transfer.Binding,
           sample: mechanism.ResolvedScene | transfer.ResolvedScene,
           ledger: Ledger, attempt: int) -> tuple[Admission, Initial | None]:
    charge = replace(binding.charge, attempt_id=attempt,
                     event_id=f"{binding.charge.event_id}-try{attempt}")
    env = Environment(binding.template, binding.permissions, binding.rule, ledger, charge,
                      binding.out / f"attempt-{attempt}", slot.bounds, slot.max_delta,
                      slot.endpoints, slot.via_links)
    if isinstance(sample, mechanism.ResolvedScene) and isinstance(binding, mechanism.Binding):
        parent = open_mechanism(sample, env)
        top = binding.material.top
    elif isinstance(sample, transfer.ResolvedScene) and isinstance(binding, transfer.Binding):
        parent = open_transfer(sample, TransferEnvironment(env, binding))
        top = sample.material.top
    else:
        raise ValueError("sample kind mismatch")
    evidence = _evidence(parent.report, parent.scene, top, env)
    goal = binding.goal
    if len(goal.roles) != 2 or goal.interval is None or goal.layer is None or goal.datatype is None:
        raise ValueError("expected registered spacing pair")
    target = Target(
        target_id=slot.pick.cell.cell_id, rule=goal.rule, layer=goal.layer, datatype=goal.datatype,
        window=goal.window, interval=goal.interval, min_count=goal.min_count, max_count=goal.max_count,
        tolerance_dbu=goal.tolerance_dbu, allowed_incidental=goal.allowed_incidental,
        object_roles=(goal.roles[0], goal.roles[1]), relation=goal.relation, axis=goal.axis,
        expect=goal.expect, match_policy=goal.match_policy, completion=goal.completion,
    )
    result = admit_initial(Scenario((target,)), evidence)
    if result.status == "ADMITTED":
        required = [Location(goal.rule, k) for g in result.goals for k in g.marker_keys]
        required.extend(Location(i.rule, k) for i in result.incidental if i.must_clear for k in i.keys)
        parent = replace(parent, policy=replace(parent.policy, targets=tuple(dict.fromkeys(required))))
        if binding.template.reference_pending or not parent.policy.targets:
            return replace(result, status="UNVERIFIED", reason="missing reference or target proof"), None
        return result, Initial(sample, parent, env, binding)
    return result, None


def _check(slot: Slot, binding: mechanism.Binding | transfer.Binding,
           sample: mechanism.ResolvedScene | transfer.ResolvedScene,
           ledger: Ledger, attempt: int) -> tuple[Admission, Initial | None]:
    try:
        return _inspect(slot, binding, sample, ledger, attempt)
    except (OSError, ValueError, KeyError, BudgetExhausted) as exc:
        return Admission("UNVERIFIED", f"{type(exc).__name__}: {exc}"), None


def _charges(ledger: Ledger, offset: int, task: str) -> tuple[Charge, ...]:
    return tuple(e.request for e in ledger.events[offset:]
                 if e.state == "charged" and e.request.task_id == task and e.request.resource == "drc")


def _cost(charges: tuple[Charge, ...], generation: int) -> Funds:
    return Funds(generation, sum(c.purpose == "baseline" for c in charges),
                 sum(c.purpose == "initial" for c in charges))


def _retryable(result: Admission) -> bool:
    # A fresh report cannot supply reference proof, a missing rule, or a wider scope.
    return result.status == "UNVERIFIED" and result.reason.startswith((
        "missing complete report:", "TimeoutError:", "OSError:", "FileNotFoundError:",
        "JSONDecodeError:", "KeyError:", "ValueError: unverified development evidence",
    ))


def _can_revise(result: Admission) -> bool:
    return bool(result.status == "REJECTED" and result.report_sha256 and (
        result.reason.startswith(("incidental: unlisted marker ", "incidental_out_of_whitelist: "))
        or any(g.reason in {"missing_marker", "wrong_site", "wrong_projection", "too_few",
                            "too_many", "unexpected_marker"} for g in result.goals)
    ))


def admit_slot(slot: Slot, history: tuple[AdmissionTrace, ...],
               plan: BatchPlan, ledger: Ledger) -> AdmissionTrace:
    pick, base = slot.pick, slot.binding
    index = next((i for i, item in enumerate(plan.selected)
                  if item.seed.task_id == pick.seed.task_id), -1)
    demand = next((d for d in plan.policy.demands if d.cell == pick.cell), None)
    if (demand is None or demand.kind != pick.seed.purpose or pick.reserved != demand.cost
            or type(slot.technical_retries) is not int or slot.technical_retries < 0
            or base.goal.relation != pick.cell.relation
            or (not pick.reserved.baseline and
                (not base.cache or base.cache.report_sha256 != demand.baseline_sha256))
            or index < 0 or plan.selected[index] != pick or base.seeds != plan.seeds
            or base.goal.rule != pick.cell.rule or pick.seed.purpose != base.template.spec.kind
            or any(t.plan != plan or t.slot.binding.registry is not base.registry for t in history)
            or tuple(t.slot.pick for t in history) != plan.selected[:len(history)]
            or index > len(history)):
        raise ValueError("wrong task order or frozen plan")
    for prior in history:
        verify_trace(prior)
    if index < len(history):
        earlier = history[index]
        if earlier.slot != slot:
            raise ValueError("frozen slot changed")
        if not earlier.pending or index != len(history)-1:
            return earlier
        last = earlier.steps[-1]
        if (ledger.balance("drc").remaining < 1 or ledger.remaining_seconds <= 0
                or last.attempt_id >= slot.technical_retries
                or sum(s.cost.initial for s in earlier.steps) >= pick.reserved.initial):
            return earlier
        frozen, original = earlier.pending
        if original.placement.sample.input_digest != last.input_digest:
            raise ValueError("changed retry input")
        offset = len(ledger.events)
        result, ready = _check(slot, frozen, original, ledger, last.attempt_id+1)
        charges = _charges(ledger, offset, pick.seed.task_id)
        retry = replace(last, attempt_id=last.attempt_id+1, previous_failure=last.result.reason,
                        cost=_cost(charges, 0), charges=charges, result=result)
        return _seal(replace(
            earlier, steps=(*earlier.steps, retry), ready=ready,
            pending=earlier.pending if _retryable(result) else None,
        ))
    steps: list[Step] = []
    cache = base.cache
    ready = None
    pending = None
    for revision in range(plan.policy.max_revisions + 1):
        if revision >= min(pick.reserved.generation, pick.reserved.initial):
            break
        seeds = assign((SeedSlot(index+1, pick.seed.purpose, revision),), plan.seeds.root,
                       plan.seeds.sampler_version, plan.seeds.batch_id)
        seed = seeds.rows[0]
        charge = replace(base.charge, revision=revision,
                         event_id=f"{base.charge.event_id}-v{revision}")
        binding = replace(base, charge=charge, out=base.out / f"v{revision}", seeds=seeds, cache=cache)
        step = Step(revision, 0, revision-1 if revision else None,
                    steps[-1].result.reason if steps else "", (), "", "",
                    Funds(generation=1), Admission("UNVERIFIED", "budget"))
        offset = len(ledger.events)
        try:
            delta = mechanism.resolve_delta(binding.template, binding.permissions, seeds, seed,
                                            charge, binding.registry, binding.rule)
            step = replace(step, parameters=(("dx", delta),))
            proposed = _preview(binding, delta)
            registry = binding.registry
            key = scene_signature(proposed.scene, registry.grid, registry.version)
            step = replace(step, signature=key.digest, input_digest=proposed.input_digest)
            if any(row.allowed and row.key == key for row in registry.history):
                denied = place_family(proposed, "development", "new", registry)
                steps.append(replace(step, result=Admission("REJECTED", denied.reason)))
                break
            if (ledger.balance("drc").remaining < 1 + int(cache is None)
                    or ledger.remaining_seconds <= 0 or cache is None and not pick.reserved.baseline):
                steps.append(step)
                break
            if isinstance(binding, mechanism.Binding):
                sample: mechanism.ResolvedScene | transfer.ResolvedScene = mechanism.sample_mechanism(
                    binding.template, seed, binding, ledger)
            else:
                sample = transfer.sample_transfer(binding.template, seed, binding, ledger)
        except (OSError, BudgetExhausted, ValueError) as exc:
            charges = _charges(ledger, offset, pick.seed.task_id)
            technical = not isinstance(exc, ValueError) or str(exc) in {
                "baseline evidence mismatch", "GDS bytes changed", "GDS changed during DRC",
                "development check artifacts changed", "transfer bytes changed",
                "flat GDS readback", "flat GDS header", "hierarchy differs from registration",
            }
            result = Admission("UNVERIFIED" if technical else "REJECTED", str(exc))
            steps.append(replace(step, result=result, cost=_cost(charges, 1), charges=charges))
            break
        if sample.placement.sample != proposed or sample.placement.key != key:
            raise ValueError("sampler differs from signature preview")
        if sample.placement.allowed:
            result, ready = _check(slot, binding, sample, ledger, 0)
            if _retryable(result):
                pending = (binding, sample)
        else:
            result = Admission("REJECTED", sample.placement.reason)
        charges = _charges(ledger, offset, pick.seed.task_id)
        steps.append(replace(step, result=result, cost=_cost(charges, 1), charges=charges))
        if not _can_revise(result) or any(
            (old.result.reason, old.result.goals) == (result.reason, result.goals)
            for old in steps[:-1]
        ):
            break
        cache = sample.baseline
    return _seal(AdmissionTrace(slot, tuple(steps), ready, plan, pending))
