"""Explore can propose a relation. Only a registered cell may be sampled."""
import json
import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.actor.session import Answer, ApiBudget, Frozen, Message, Request, Service
from rsi_eda.runtime.budget import reserve
from rsi_eda.wide.catalog import Permissions, TemplateRef, register_template


@dataclass(frozen=True)
class Fact:
    origin: str
    kind: str
    text: str


@dataclass(frozen=True)
class Context:
    snapshot: str
    facts: tuple[Fact, ...]
    budget: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Cell:
    rule: str
    relation: str
    restriction: str

    @property
    def cell_id(self) -> str:
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Option:
    rule: str
    restriction: str
    template: TemplateRef


@dataclass(frozen=True)
class Registry:
    catalog: tuple[Option, ...]
    permissions: Permissions
    registered: tuple[Cell, ...]
    frozen: Context


@dataclass(frozen=True)
class Audit:
    frozen: Frozen
    budget: ApiBudget
    path: Path
    replay_sha256: str | None = None


@dataclass(frozen=True)
class CellProposals:
    approved: tuple[Cell, ...]
    pending: tuple[Cell, ...]
    archive: str


def _request(context: Context, registry: Registry, frozen: Frozen) -> Request:
    kinds = {"coverage", "interaction", "feedback", "experience"}
    if (context != registry.frozen or not re.fullmatch("[0-9a-f]{64}", context.snapshot)
            or any(f.origin != "development" or f.kind not in kinds or type(f.text) is not str
                   for f in context.facts)
            or len(dict(context.budget)) != len(context.budget)
            or any(type(n) is not int or n < 0 or not re.fullmatch(r"[\w-]+", key)
                   for key, n in context.budget)):
        raise ValueError("invalid or non-development Explore context")
    catalog = []
    for option in registry.catalog:
        item = option.template
        if register_template(item.spec, item.source, registry.permissions) != item:
            raise ValueError("template reference")
        catalog.append({
            "rule": option.rule, "restriction": option.restriction,
            "template": item.spec.name, "version": item.spec.version, "kind": item.spec.kind,
            "roles": item.spec.roles, "family": item.source.family_id, "digest": item.digest,
        })
    text = json.dumps({"mode": "wide", "purpose": "explore", "catalog": catalog,
                       **asdict(context)}, sort_keys=True, ensure_ascii=False)
    return Request(frozen=frozen.digest, phase="act", messages=(
        Message(role="system", content=frozen.prompt), Message(role="user", content=text),
    ))


def _response(request: Request, model: Service | None, audit: Audit) -> tuple[str, str]:
    ledger, charge = audit.budget.ledger, audit.budget.charge
    if charge.resource != "api" or charge.purpose != "explore" or not charge.batch_id:
        raise ValueError("missing Explore API binding")
    booked = replace(charge, input_digest=request.digest)
    if audit.replay_sha256 is not None:
        data = audit.path.read_bytes()
        if sha256(data).hexdigest() != audit.replay_sha256:
            raise ValueError("changed Explore archive")
        record = json.loads(data)
        events = record.get("events", [])
        usage = record.get("usage")
        if (record.get("charge") != asdict(booked)
                or record.get("request") != json.loads(json.dumps(asdict(request)))
                or record.get("frozen") != json.loads(json.dumps(audit.frozen.sealed()))
                or not isinstance(record.get("response"), str) or not isinstance(usage, dict)
                or any(type(n) is not int or n < 0 for n in usage.values())
                or [e["state"] for e in events] != ["reserved", "charged", "started", "completed"]
                or any(e["request"] != asdict(booked) for e in events)):
            raise ValueError("Explore replay mismatch")
        return record["response"], audit.replay_sha256
    if model is None:
        raise ValueError("explicit replay digest or service required")
    with audit.path.open("xb") as out:
        start = len(ledger.events)
        result: dict[str, object] = {
            "frozen": audit.frozen.sealed(), "request": asdict(request), "charge": asdict(booked),
        }
        try:
            permit = reserve(ledger, booked)
            waiting = permit.start(lambda timeout: model.start(request, timeout))
            try:
                answer = waiting()
                if not isinstance(answer, Answer):
                    raise ValueError("invalid answer")
                result.update(response=answer.raw, usage=dict(answer.usage))
                if any(cost < 0 for cost in answer.usage.values()):
                    raise ValueError("invalid usage")
            except BaseException as exc:
                permit.fail(type(exc).__name__)
                raise
            permit.complete()
        finally:
            result["events"] = [asdict(e) for e in ledger.events[start:] if e.request == booked]
            data = json.dumps(result, default=str, sort_keys=True, ensure_ascii=False).encode()
            out.write(data)
    return answer.raw, sha256(data).hexdigest()


def _cell_proposals(rows: object, registry: Registry, digest: str) -> CellProposals:
    """Validate proposed cells against the registered catalog and permission."""
    if not isinstance(rows, list):
        raise ValueError("expected Explore cell list")
    approved: list[Cell] = []
    pending: list[Cell] = []
    allowed = {(option.rule, option.restriction) for option in registry.catalog}
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"rule", "relation", "restriction"}
                or not all(type(v) is str and re.fullmatch(r"[\w.-]+", v) for v in row.values())):
            raise ValueError("invalid cell proposal")
        cell = Cell(**row)
        if (cell.rule, cell.restriction) not in allowed:
            raise ValueError("unauthorized rule or restriction")
        destination = approved if cell in registry.registered else pending
        if cell not in destination:
            destination.append(cell)
    return CellProposals(tuple(approved), tuple(pending), digest)


def propose_cells(context: Context, model: Service | None, registry: Registry,
                  audit: Audit) -> CellProposals:
    request = _request(context, registry, audit.frozen)
    raw, digest = _response(request, model, audit)
    return _cell_proposals(json.loads(raw), registry, digest)
