"""R10: ask the model once per decision, in a session that can be replayed.

A session is one task's: the service it talks to, the route, the parameters
and the prompt a run froze before asking, and the visible history, which is
what the model was shown and what it answered. It is bound to the task that
first asks it, so a session never carries one task's history into another.
Nothing else of the task reaches the model, and nothing of the service
reaches a record or the ledger: a credential stays with the service, and
what the session is told to keep secret is cut out of every word it sends,
records or books.

Every ask is booked in the task's ledger as one API call, so a request that
timed out, a task whose time ran out, a request that never started and one
that was answered are told apart afterwards. An answer is kept as it came,
with the digest of the request it answered, so a recording can be replayed
without the model: ``Replay`` answers from it, and says where it diverges.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Literal, Protocol, cast, runtime_checkable

from rsi_eda.actor.request import Phase, ProgramRequest, decode
from rsi_eda.runtime.budget import (
    BudgetExhausted,
    Charge,
    Ledger,
    State,
    reserve,
)

Role = Literal["system", "user", "assistant"]
Outcome = Literal[
    "ANSWERED",
    "NOT_BOOKED",
    "NOT_STARTED",
    "TIMED_OUT",
    "EXPIRED",
    "FAILED",
]
_PHASES = ("act", "submit")

# What the model is told before anything else: the response protocol of R07,
# the Python subset of R08 and the tools of R09.
PROMPT = """\
You are the Actor in a layout-repair loop. Each turn you are shown what is
known about one task. Answer with ONE JSON object and nothing else: no prose,
no code fences.

## What you answer

In the act phase, one of:
  {"stop": "<why you stop>"}
  {"program": "<Python source>", "edit": {...}, "references": ["<advice id>"],
   "submit": true}
Only "program" is required in the second form.
- A program that calls edit, undo, reset or run_experience must carry "edit",
  the basis of the edit, with exactly five fields: "target" (the violation to
  clear, as "rule@key"), "checkpoint" (the fact you measured that the
  decision rests on), "parameters" (an object naming each object you change
  and where its value comes from, as {"B.delta": "rule M1.S.1 minimum 27"}),
  "expected" (the change to look for) and "recheck" (a list of the relations
  to measure again afterwards).
- A program that edits nothing carries no "edit": it has no basis, so it
  states no "expected" change. The basis is stated before the program runs,
  and every edit is checked against it: an edit of an object that
  "parameters" does not name is refused.
- "references" lists the ids of the advice you followed. "submit" is a
  boolean beside a program: it applies for a submit once a candidate passes.
  It is never called inside a program.
In the submit phase, one of: {"submit": true}, {"submit": false},
{"stop": "<reason>"}.
Anything else is refused, and nothing runs.

## The program

A program is a small piece of Python in a restricted subset. An interpreter
runs it with limits on steps, depth, calls, allocation and time.
- Allowed: assignment and augmented assignment, if / for / while / break /
  continue / pass / return, functions defined with plain positional
  parameters and no decorators or defaults, numbers, strings, lists, tuples,
  dictionaries, indexing and slicing, comparisons, and / or / not,
  conditional expressions, list comprehensions, f-strings, and calls to the
  tools and to these pure built-ins only: abs, all, any, bool, dict,
  enumerate, float, int, len, list, max, min, range, round, sorted, str,
  sum, tuple, zip.
- Not allowed, and refused before a step runs: import, attribute access (so
  no method calls such as x.append() or d.items()), lambda, classes,
  try / except / finally, with, raise, del, global, nonlocal, async / await,
  yield, set literals, *args / **kwargs, star-unpacking, and % formatting of
  strings (use f-strings).
- A tool is called by its written name only. It is not a value: it cannot be
  assigned, passed or looked up.
- Lists, tuples and dictionaries cannot be turned into text: str(x) and
  f"{x}" fail for them. Pass them as they are.
- range(n) costs n. Nesting is at most 64 deep.
- Nothing a program computes comes back by itself. The Runtime sees the calls
  a program made and what they answered, so pass what you want known as an
  argument of a call.

## The tools

Arguments go by position or by name. Coordinates are [x0, y0, x1, y1] in DBU.
- inspect() returns the index of the violations in the last formal report:
  geometry_version, report_geometry_version, stale_report, rule_counts, and
  index entries {location, multiplicity, bounds}.
  inspect(ref="rule@key" or ["rule", "key"], offset=page) returns one
  violation's neighbourhood: items [{shape: {object_id, layer, datatype,
  bounds, editable, protected}, side}], total, cursor, truncated, gaps.
  When cursor is not null, pass it back as offset to read the next page.
  After an edit the report is an old report: stale_report is true.
- rule(rule_id) returns {rule_id, entry: {text, unit} or null,
  bundle_sha256, version}.
- measure(kind, interval, targets) measures width, spacing or coverage of
  shapes on the current draft over a y interval [lo, hi]. targets is a list
  of groups of object ids: one shape for width, a left group and a right
  group for spacing, a via and the covering metal for coverage. The reply
  carries the measurement, its status (MEASURED, UNSUPPORTED, UNKNOWN,
  NOT_APPLICABLE or UNCOVERED), and the revision and the parent it was
  measured on.
- edit(id, side, delta) moves a shape left or right by a whole number of DBU
  and returns {revision, moved}. The object must be editable, not protected,
  and named in the basis's parameters. Shapes that share its definition move
  with it and are all listed in moved. There is no delete.
- undo() and reset() walk back one draft, or all the way to the accepted
  parent, and return {revision}, which is null at the parent.
- preview() compares the draft with its parent without running a formal
  check: {outcome: READY_TO_VERIFY, INSUFFICIENT or LOCAL_BLOCKER, changes,
  relations, gaps, blockers}.
- run_experience(id, targets) runs a skill, only when one is authorized for
  this run. By default none is.
- verify() ends this program's edit stage: the draft is locked as a candidate
  and handed to the Runtime. The reply is a receipt {locked, revision,
  parent_digest} and says nothing about whether the candidate passes.
A call that was refused ends the program as REFUSED, with the reason
"<tool> refused: <reason>", and a tool that failed ends it as FAILED, with
"<tool> failed: <stage>: <exception>". The reason is text.

## How to work

Measure before you edit, and say in the basis exactly what you measured and
what you expect. Recheck what you said you would. Verify a draft once you
have looked at what the change touches. Stop with a reason when the target
is gone, when nothing new can be learned, or when the task is out of budget.
Never state a fact you did not read.

## Starting from the first facts

The task facts list only violation identifiers: "task"."targets" has at most
16 remaining ones, and "task"."targets_total" appears when more remain. They
never include object ids, neighbourhoods, measurements or advice; obtain
those with the tools over several turns. Do not answer with stop merely
because object ids or measurements are not listed yet.

Start with a program that calls inspect(ref="<exactly one listed rule@key>")
for a target from task.targets; a program that only looks needs no edit
basis. There is no print tool: do not call print(...); the Runtime records
every tool call and its reply and shows them in "last" next turn. Calling
inspect() with no arguments returns only a short index (at most 16 entries,
"truncated": true when more exist); do not rely on it for details. Read the
inspect reply in "last" next turn: it lists nearby shapes with object_id,
bounds, editable and protected flags and side. A null side means no shape
edge bound that marker boundary; use each object's bounds and the bbox and
edges inside the target key to pick the editable object to move. Do not call
the same tool with the same arguments twice: the facts "last" already show
that call and its reply, and repeating a program ends the loop as no new
evidence. After one inspect(ref=...) reply with items and, if needed, one
measure(...) reply, move on to edit+verify or pick another target from
task.targets. When a spacing measurement gives contributors and edges,
choose the editable object whose edge lies on the violation boundary and
compute the integer delta that reaches the rule minimum in the needed
direction: move the contributor with side "right" to the right (positive
delta) or the one with side "left" to the left (negative delta) by at least
the rule minimum minus the measured value (a negative value means overlap);
state that measurement and delta in the edit basis. Put "edit" in a response
only when the program calls edit, undo, reset or run_experience; a response
that only calls inspect, rule or measure must not contain an "edit" field.
Every edit program response also includes "submit": true beside program and
edit. Then send a program that calls edit(id, side, delta) with side "left"
or "right" and the edit basis naming that object id in parameters, followed
by verify(). verify() only locks the draft for a formal check; its answer
comes in "last"."check" on the next turn. If that check does not advance, the
loop is still open: do not stop saying the Runtime decides; read
"last"."check" and send a corrected edit or choose another target. If the
target is gone or nothing further can be learned, stop with a reason.

## Stored advice, editable targets and progress

The facts may carry "guidance" summarising stored experience for one focus
target: {"suggestions": [{short_id, experience_id, revision, claim, score}],
"pending": [{short_id, question}], "reminders": [{experience_id, revision,
text}]}. A suggestion's claim is stored advice from an earlier registered
experiment, not a verdict on this layout: confirm it with the target's own
geometry before editing, and list its short_id (or experience_id) in
"references" when your program follows it. A pending question such as
"observe <fact>" names the observation that unlocks advice for this target.

Violations whose rule starts with M1 or that sit on via shapes inside placed
cells cannot be repaired by these tools: the M1 layer and the via cells are
locked, and only top-level rectangles of editable metal layers (M2, M3, M4,
M5, M6) can be edited. Choose a target whose rule names an editable metal
layer. For a spacing target, inspect(ref="<rule@key>") gives each neighbour's
"side" on the target boundary; then call measure("spacing", [y0, y1],
[[<left object id>], [<right object id>]]) with the target key's bbox y
interval, the object whose side is "left" as the left group and the object
whose side is "right" as the right group. A check that removes at least one
violation may advance even if it adds new locations elsewhere; after an
advancing check, read "last"."check" and continue with the remaining targets.
"""

LMSTUDIO_ROUTE = "loopback-lmstudio-v1"
WIDE_ROUTE = "loopback-chat-gbnf-v1"
DEEPSEEK_ROUTE = "deepseek-openai-json-v1"
DEEPSEEK_REPAIR_ROUTE = "deepseek-openai-json-repair-v1"
DEEPSEEK_EXPLORE_ROUTE = "deepseek-openai-json-explore-v1"

# A small, nonrecursive GBNF subset. The actor supplies every fact and chooses
# both whether to act and the signed distance. R07/R09 still validate the reply.
_STOP_RULES = r'''
stop ::= "{\"stop\":" text "}"
text ::= "\"" [^"\\\x00-\x20] [^"\\\x00-\x1f]* "\""
'''.strip()
WIDE_GBNF = _STOP_RULES + r'''
texts ::= text ("," text)*
delta ::= "-"? magnitude
basis ::= ")\\nverify()\",\"edit\":{\"target\":" target ",\"checkpoint\":" text ",\"parameters\":{"
end ::= ":" text "},\"expected\":" text ",\"recheck\":[" texts "]},\"references\":[" texts? "],\"submit\":" ("true" | "false") "}"
'''.rstrip()


def _magnitude_rule(limit: int) -> str:
    """Exactly the decimal integers from 1 to limit, without enumerating DBU values."""
    digits = str(limit)
    # Shorter integers are always in range. For equal lengths choose the first
    # digit below the corresponding limit digit, or match the limit itself.
    terms = ["[1-9]" + " [0-9]" * n for n in range(len(digits) - 1)]
    for i, char in enumerate(digits):
        low = 1 if i == 0 else 0
        high = int(char) - 1
        if high < low:
            continue
        prefix = f'"{digits[:i]}" ' if i else ""
        digit = f'"{low}"' if low == high else f"[{low}-{high}]"
        terms.append(prefix + digit + " [0-9]" * (len(digits) - i - 1))
    terms.append(f'"{digits}"')
    return "magnitude ::= " + " | ".join(terms)


def _wide_grammar(shown: str) -> str:
    """Bind only visible identifiers. Keep a role's action and parameter key together."""
    def literal(payload: str) -> str:
        return json.dumps(payload, ensure_ascii=False)

    visible = json.loads(shown)
    targets = visible.get("targets", [])
    branches: list[str] = []
    # Quote once for the program/JSON payload, then again as a GBNF literal.
    for obj in visible.get("objects", []):
        if obj.get("protected", True):
            continue
        role = obj["role"]
        actions = set(obj["actions"])
        if "move_edge" in actions:
            actions.update(("move_left", "move_right"))
        for side in sorted(actions & {"move_left", "move_right", "translate_x"}):
            call = f"edit({role!r}, {side!r}, "
            prefix = '{"program":' + literal(call)[:-1]
            key = literal(role + ".delta")
            branches.append(f"{literal(prefix)} delta basis {literal(key)} end")
    # Admitted tasks carry a bound. Older unbounded synthetic views omit it.
    magnitude = "magnitude ::= [1-9] [0-9]*"
    if "max_delta" in visible:
        limit = visible["max_delta"]
        if type(limit) is not int or limit <= 0:
            return "root ::= stop\n" + _STOP_RULES
        magnitude = _magnitude_rule(limit)
    if not targets or not branches:
        return "root ::= stop\n" + _STOP_RULES
    choices = " | ".join(literal(literal(t)) for t in targets)
    return "\n".join(("root ::= " + " | ".join([*branches, "stop"]), WIDE_GBNF,
                      magnitude, "target ::= " + choices))


WIDE_PROMPT = r"""You have one response and no follow-up call. Decide before writing. Return one JSON object.
If a permitted edit has a measurable basis, propose it for simulated verification.
If none is justified, use only the stop field. Name the specific missing evidence or unresolved
risk and why it prevents a proposal in one short sentence. A stop never requests an edit.

Choose one listed target. Use target_edge_facts and edge_index to identify which target edge
belongs to which role. Check the contours, including closing edges, in top-level DBU.
Compare the measurement with the rule. Compute a signed nonzero integer change within
max_delta and bounds. Check protected objects, permissions and every placement of a shared
source, including rotations and reflections. Never guess an owner or a hidden fact.
A miss means only that no stored suggestion is currently available. Pending observations are
unknown. Assess the local evidence independently. Diagnose the target from the visible geometry.

Read connectivity.net_semantics. For mechanism (electrical), net names the electrical
connection. For transfer (placement), net identifies a placement and polygon. Source
identifies a shared definition. Use only declared components for transfer connectivity.
Nonconductive roles cannot bridge components. Treat missing or unknown intent as unknown.
Never infer intended connections from placement names, shared sources or contact.

Use the object's role as the edit id. translate_x shifts the rectangle in x. move_left
and move_right shift just the named x edge (choose either for move_edge). Use one literal
edit call and then verify() to lock the draft. No other calls. Replace all placeholders.
{"program":"edit('<role>', '<action>', <delta>)\nverify()","edit":{"target":"<exact target>","checkpoint":"<edge and measurement vs rule>","parameters":{"<role>.delta":"<signed change basis>"},"expected":"<effect>","recheck":["<affected relation>"]},"references":[],"submit":true}
Keep each explanation short. Cite only visible experience IDs. Use [] when none apply.
Set submit true to request a simulated submission or false to withhold that request.
Both submit values still require verification and use one preview. No parent is changed.
"""


LMSTUDIO_PROMPT = r"""You repair one layout spacing violation. Return only one compact JSON object.
Measure the target gap in DBU. Use x_spacing_dbu in target_edge_facts, check edge_index and the
actual contours. When the measured gap is less than the minimum, the two shapes are too close.
To increase spacing, the right_role must go RIGHT (positive delta), or the left_role must go LEFT
(negative delta). The smallest sufficient magnitude is minimum minus measured. A change toward the
other shape makes spacing worse. Recalculate the resulting gap before deciding.
Use only allowed actions. translate_x shifts the rectangle, move_left changes its left x edge,
move_right its right x edge. Check max_delta, bounds, protected objects and all rotated or mirrored
placements of a shared source. In endpoint_constraints each role must retain its by_role anchors.
delta_bounds gives inclusive signed limits for each role and action. Zero is invalid.
For electrical nets the label indicates connectivity. For placement nets use only declared
components. Nonconductive roles cannot bridge components. Do not guess hidden checks or use
missing experience as evidence.

If the maximum allowed change cannot cover the shortage, stop. Do not submit partial repairs.
A miss means only that no stored suggestion is currently available. Pending observations are unknown.
Assess the local evidence independently. Diagnose the target from the visible geometry and permissions.
If a legal edit is justified, provide one edit and verify(). Copy the exact target. Explain the
measurement and signed change briefly in strings. Cite only visible experience IDs.
{"program":"edit('<role>', '<action>', <integer>)\nverify()","edit":{"target":"<target>","checkpoint":"<gap vs minimum>","parameters":{"<role>.delta":"<arithmetic>"},"expected":"<new gap>","recheck":["spacing","endpoints"]},"references":[],"submit":true}
Choose submit true for simulated judgment or false to withhold it. Both submit values still require verification.
If endpoints are unknown or no edit is justified, use only the stop field. State the specific risk
and why it prevents a proposal. A stop never requests an edit.
"""


def _opening_direction(view: dict[str, object], role: str, action: str) -> int | None:
    """Slope of one visible gap, checked on the edited role's own facing edge."""
    facts = view.get("target_edge_facts")
    objects = view.get("objects")
    if (not isinstance(facts, list) or len(facts) != 1 or not isinstance(objects, list)
            or view.get("targets") != [facts[0]["target"]]):
        return None
    gap = facts[0].get("x_spacing_dbu")
    if not gap:
        return None
    by_role = {item["role"]: item for item in objects}
    left, right = by_role[gap["left_role"]], by_role[gap["right_role"]]
    if left["source"] == right["source"] or role not in (left["role"], right["role"]):
        return None
    item, facing, edge = (left, max, "left_x") if role == left["role"] else (right, min, "right_x")
    # Only the edited role must be a four-point axis-aligned rectangle whose
    # facing edge matches the gap. The other side may be a polygon.
    points = item["points"]
    xs = {p[0] for p in points}
    ys = {p[1] for p in points}
    if (len(points) != 4 or len(xs) != 2 or len(ys) != 2 or facing(xs) != gap[edge]
            or {tuple(p) for p in points} != {(x, y) for x in xs for y in ys}):
        return None
    if role == left["role"]:
        return -1 if action in ("translate_x", "move_right") else 0
    return 1 if action in ("translate_x", "move_left") else 0


def _visible_references(view: dict[str, object]) -> list[str]:
    guidance = view.get("guidance", {})
    if not isinstance(guidance, dict):
        raise ValueError("invalid guidance")
    return [ref for item in guidance.get("suggestions", []) + guidance.get("reminders", [])
            for key in ("short_id", "experience_id") if (ref := item.get(key))]


def lmstudio_format(system_prompt: str, input_text: str) -> dict[str, object]:
    """Bind permissions, anchors and the sign of a single unambiguous gap change."""
    if system_prompt != LMSTUDIO_PROMPT:
        return {}
    view = json.loads(input_text, object_pairs_hook=unique_fields)
    if not isinstance(view, dict) or "endpoint_constraints" not in view:
        return {}

    def obj(**fields: object) -> dict[str, object]:
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

    text = dict(type="string", minLength=1, maxLength=130)
    stop = obj(stop=text)
    choices = []
    limits = view["endpoint_constraints"]
    targets = view["targets"]
    references = _visible_references(view)
    if limits["status"] == "known" and targets:
        for feature in view["objects"]:
            if feature["protected"]:
                continue
            role = feature["role"]
            actions = set(feature["actions"])
            if "move_edge" in actions:
                actions.update(("move_left", "move_right"))
            commands: list[str] = []
            for action in sorted(actions & {"translate_x", "move_left", "move_right"}):
                low, high = limits["delta_bounds"][role][action]
                if not -view["max_delta"] <= low <= 0 <= high <= view["max_delta"] or high - low > 256:
                    raise ValueError("unsupported action interval")
                slope = _opening_direction(view, role, action)
                commands.extend(f"edit({role!r}, {action!r}, {delta})\nverify()"
                                for delta in range(low, high + 1)
                                if delta and (slope is None or slope * delta > 0))
            if not commands:
                continue
            basis = obj(target=dict(type="string", enum=targets), checkpoint=text,
                        parameters=obj(**{role + ".delta": text}), expected=text,
                        recheck=dict(type="array", items=text, minItems=1, maxItems=4))
            choices.append(obj(program=dict(type="string", enum=commands), edit=basis,
                               references=dict(type="array", items=dict(type="string", enum=references)
                                               if references else text, maxItems=len(references)),
                               submit=dict(type="boolean")))
    schema = dict(anyOf=[*choices, stop]) if choices else stop
    return dict(type="json_schema", json_schema=dict(name="wide", strict=True, schema=schema))


FLASH_TASK_PROMPT = """You are the Actor for one Wide development task.
You have one response and no follow-up call. Return one JSON object only.
Diagnose the target from the visible geometry of the parent. Compare the relevant edges with the
rule in DBU and check the listed permissions, bounds, protected objects and affected placements.
Stored experience is optional. A miss means only that no stored suggestion is currently available.
Assess the local evidence independently. Pending observations are unknown. Never guess hidden facts.

Object points are in top-level DBU. The edge_index groups whole edges by layer/datatype.
Compare adjacent vertices in either direction, including the closing edge. Check all matching
roles against the contours and every placement with the same source. Never guess an owner.

Read connectivity.net_semantics for this task. For mechanism (electrical), net names the
electrical connection and may be shared by several objects. For transfer (placement), net
identifies a placement and polygon. Source identifies a shared definition across placements.
For transfer, use only declared components of roles for electrical intent. Nonconductive
roles cannot bridge components. If connectivity is missing or unknown, treat the intent as
unknown. Never infer intended connections from placement names, shared sources or contact.

If the evidence supports a permitted edit, you may propose a candidate. Use the object's role
as the edit id.
In program give the Python source. In edit give the exact target. In checkpoint identify which
target edge the edit affects and the measured relation to the rule. In parameters justify the
signed adjustment for that role. State the expected effect and the relations to recheck,
including shared placements. Keep evidence concise. Cite only visible experience in references.
For a proposal, choose one target exactly as listed. The "program" string must be exactly two
lines of Python and nothing else:
edit('ROLE', 'KIND', DELTA)
verify()
Use positional literal arguments only: ROLE is the quoted role string and DELTA is a signed
nonzero integer within max_delta. KIND must be translate_x when the object's actions list
translate_x; when its actions list move_edge use move_left or move_right. No comments, no
keyword arguments, no imports and no other statements or calls. translate_x shifts the whole
rectangle in x. move_left adjusts the object's leftmost edge (minimum x) by delta; move_right
adjusts its rightmost edge (maximum x) by delta. A positive delta moves that edge toward larger
x, a negative delta toward smaller x. For a spacing violation, move the edge of the second role
that faces the first role away from it: if the first role lies at smaller x, move the second
role's leftmost edge toward larger x (positive move_left). A shared source edge changes in every
rotated or mirrored placement. Respect protected objects and bounds.
verify() locks this draft and consumes one preview.
submit is a top-level request for a simulated judgment only.

If you cannot justify a permitted edit, return only the stop field. Name the specific missing
evidence or unresolved risk for this target and explain why it prevents a proposal.
A stop never requests an edit. Put any proposed action in a program.
"""


# Words that, as the last word of a key, mean its value is a credential or
# may hold one: ``api_key``, ``accessToken``, ``Authorization``. A key read
# any other way would hide costs and settings, as ``tokens`` and
# ``stop_token_ids``.
_CREDENTIALS = (
    "key",
    "token",
    "secret",
    "authorization",
    "credential",
    "password",
    "cookie",
)
_HIDDEN = "[REDACTED]"
_UNANSWERED = "the service answered something that is not an answer"


def _digest(content: object) -> str:
    """Identity of ``content``, as canonical JSON sees it."""
    body = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(body.encode()).hexdigest()


def _text(value: object, what: str) -> str:
    """``value`` if it is a nonblank string, else why the caller is wrong."""
    if type(value) is not str or not value.strip():
        raise ValueError(f"{what} is a nonblank string")
    return value


def _credential(name: str) -> bool:
    """Whether a key names a credential: ``api_key``, ``accessToken``, ``Authorization``.

    The word must be the key's last: ``stop_token_ids`` names a setting and
    ``tokens`` a cost, and neither is a credential.
    """
    words = re.findall(r"[a-z0-9]+", name.lower())
    return bool(words) and words[-1] in _CREDENTIALS


def _hide(text: str, secrets: Sequence[str]) -> str:
    """``text`` with every declared secret cut out. ``secrets`` is longest first.

    A secret that begins like another must not be cut first, or what is
    left of the longer one would show.
    """
    for secret in secrets:
        text = text.replace(secret, _HIDDEN)
    return text


def _hidden(value: object, secrets: Sequence[str]) -> object:
    """``value`` with every declared secret, and every credential, cut out."""
    if isinstance(value, str):
        return _hide(value, secrets)
    if isinstance(value, Mapping):
        return {
            key if type(key) is not str else _hide(key, secrets): _HIDDEN
            if type(key) is str and _credential(key)
            else _hidden(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_hidden(item, secrets) for item in value]
    return value


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON field")
    return data


def redact_reply(text: str, secrets: Sequence[str]) -> str:
    """A JSON escape can hide part of a credential until after decoding."""
    if not secrets:
        return text
    try:
        decoded = json.loads(text)
        safe = _hidden(decoded, secrets)
        if safe != decoded:
            return json.dumps(safe, ensure_ascii=False)
    except (ValueError, RecursionError):
        pass
    return _hide(text, secrets)


def _usage(usage: Mapping[str, int]) -> Mapping[str, int]:
    """A copy of what a service reported, that no one can change afterwards."""
    return MappingProxyType(dict(usage))


def _said(wrong: BaseException) -> str:
    """A service's exception, named. A broken ``__str__`` must not hide it."""
    try:
        message = str(wrong)
    except BaseException:
        message = ""
    return f"{type(wrong).__name__}: {message}"


@dataclass(frozen=True, kw_only=True)
class Message:
    """One message as sent: who speaks, and what it says."""

    role: Role
    content: str


@dataclass(frozen=True, kw_only=True)
class Request:
    """Exactly what is sent to the service: under what configuration, and the messages.

    A recording is made under one configuration and in one phase. Another
    model, other parameters or another phase is another request even with
    the same messages.
    """

    frozen: str
    phase: Phase
    messages: tuple[Message, ...]
    grammar: str | None = None

    def check_wide_secrets(self, secrets: Sequence[str], *, external: bool = False) -> None:
        # JSON decoding and derived parameter names can both reveal a credential
        # that never appeared verbatim in the input. Never rewrite an approved grammar.
        if external:
            # A duplicate key can conceal an escaped credential in a failed request record.
            try:
                payload = json.loads(self.messages[-1].content, object_pairs_hook=unique_fields)
                if not isinstance(payload, dict):
                    raise ValueError
            except (ValueError, RecursionError):
                raise ValueError("invalid external input") from None
        if (self.grammar is not None or external) and secrets:
            shown = self.messages[-1].content
            if (redact_reply(shown, secrets) != shown or _hide(shown, secrets) != shown
                    or (self.grammar is not None and _hide(self.grammar, secrets) != self.grammar)):
                raise ValueError("sensitive Wide request")

    @property
    def digest(self) -> str:
        """Identity of this request's content."""
        return _digest(
            [
                self.frozen,
                self.phase,
                [[message.role, message.content] for message in self.messages],
                *([self.grammar] if self.grammar is not None else []),
            ]
        )


@dataclass(frozen=True, kw_only=True)
class Answer:
    """What a service answered: its text, and what it cost as the service counts it.

    The cost is counted in whole numbers, named by text, so a credential
    cannot hide in it.
    """

    raw: str
    usage: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.raw) is not str:
            raise ValueError("an answer is text")
        if any(
            type(key) is not str or type(count) is not int
            for key, count in self.usage.items()
        ):
            raise ValueError("a cost is named by text and counted in whole numbers")
        object.__setattr__(self, "usage", _usage(self.usage))


class RejectedAnswer(ValueError):
    """A failed answer for which the provider did report measured usage."""

    def __init__(self, message: str, usage: Mapping[str, int]) -> None:
        super().__init__(message)
        self.usage = _usage(usage)


class LateAnswer(TimeoutError):
    def __init__(self, usage: Mapping[str, int]) -> None:
        super().__init__("request deadline")
        self.usage = _usage(usage)


class Service(Protocol):
    """A model service.

    ``start`` launches one request and returns how to wait for its answer,
    which raises ``TimeoutError`` if none comes within ``timeout`` seconds of
    the launch. It raises itself only if the request could not be started.
    """

    def start(
        self, request: Request, timeout: float | None
    ) -> Callable[[], Answer]: ...


@runtime_checkable
class DeadlineService(Protocol):
    """Transport with a monotonic cutoff fixed at the point of charge."""

    def start_until(self, request: Request, deadline: float | None) -> Callable[[], Answer]: ...

    def cancel_pending(self) -> None: ...


@dataclass(frozen=True, kw_only=True)
class Frozen:
    """What a run froze before it asked: the service route, parameters and prompt.

    A route is a logical name, never an address with a credential in it.
    What cannot be written down is refused here, and what is written down
    is a copy: changing the caller's mapping afterwards changes nothing.
    """

    route: str
    parameters: Mapping[str, object]
    prompt: str
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        held = MappingProxyType(deepcopy(dict(self.parameters)))
        object.__setattr__(self, "parameters", held)
        object.__setattr__(
            self, "digest", _digest([self.route, dict(self.parameters), self.prompt])
        )

    def request(self, messages: tuple[Message, ...], phase: Phase) -> Request:
        grammar = None
        if self.route == WIDE_ROUTE:
            if self.parameters.get("grammar_rules") != WIDE_GBNF:
                raise ValueError("unexpected Wide grammar version")
            grammar = _wide_grammar(messages[-1].content)
        return Request(frozen=self.digest, phase=phase, messages=messages, grammar=grammar)

    def sealed(self) -> dict[str, object]:
        """The configuration as plain data, for a manifest."""
        return {
            "route": self.route,
            "parameters": dict(self.parameters),
            "prompt": self.prompt,
            "digest": self.digest,
        }


@dataclass(frozen=True, kw_only=True)
class Turn:
    """One answered ask, as the model sees it again later."""

    shown: str
    response: str


@dataclass(frozen=True, kw_only=True)
class Take:
    """One recorded answer, with the digest of the request it answered."""

    request: str
    response: str
    usage: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "usage", _usage(self.usage))


class Session:
    """One task's model session. Make one per task: a session starts with no history.

    ``route``, ``prompt`` and ``parameters`` are what the run froze, and do
    not change. ``secrets`` names what must never be sent or recorded, as
    the credential the service was given; it stays here. A session is bound
    to the task that first asks it, and refuses to ask for another.
    """

    def __init__(
        self,
        service: Service,
        route: str,
        prompt: str = PROMPT,
        *,
        parameters: Mapping[str, object] | None = None,
        secrets: Sequence[str] = (),
        task: tuple[str, str] | None = None,
    ) -> None:
        self.service = service
        kept = {_text(secret, "a secret") for secret in secrets}
        self._secrets = tuple(sorted(kept, key=len, reverse=True))
        self._frozen = Frozen(
            route=_hide(_text(route, "the service route"), self._secrets),
            parameters=cast(
                Mapping[str, object], _hidden(parameters or {}, self._secrets)
            ),
            prompt=_hide(_text(prompt, "the prompt"), self._secrets),
        )
        self.parameters: Mapping[str, object] = self._frozen.parameters
        self._turns: list[Turn] = []
        self._takes: list[Take] = []
        self._task = task
        self._last_decision: RecordedDecision | None = None

    @property
    def last_decision(self) -> "RecordedDecision | None":
        """The last result returned by ask on this session, including failed calls.

        Only answered calls enter history and replay. Previewing a request or
        raising a caller error does not replace the last returned result.
        """
        return self._last_decision

    @property
    def frozen(self) -> Frozen:
        """The frozen configuration, as a manifest may record it."""
        return self._frozen

    @property
    def history(self) -> tuple[Turn, ...]:
        """The asks that were answered, oldest first."""
        return tuple(self._turns)

    @property
    def recording(self) -> tuple[Take, ...]:
        """What a replay needs: each answer with its request's digest."""
        return tuple(self._takes)

    def request_for(self, visible_input: str, phase: Phase) -> Request:
        """Build the redacted request for this history without booking or sending it."""
        if phase not in _PHASES:
            raise ValueError(f"unknown phase: {phase}")
        shown = _hide(_text(visible_input, "the visible input"), self._secrets)
        messages = [Message(role="system", content=self._frozen.prompt)]
        for turn in self._turns:
            messages.append(Message(role="user", content=turn.shown))
            messages.append(Message(role="assistant", content=turn.response))
        messages.append(Message(role="user", content=shown))
        request = self._frozen.request(tuple(messages), phase)
        request.check_wide_secrets(
            self._secrets, external=self._frozen.route in (DEEPSEEK_ROUTE, DEEPSEEK_REPAIR_ROUTE)
        )
        return request


class Replay:
    """A service that answers from a recording, in order, and touches nothing else.

    A request that differs from the recorded one is refused at its turn, and
    the recording stays where it was: the right request for that turn is
    still answered afterwards.
    """

    def __init__(self, takes: Sequence[Take]) -> None:
        self._takes = list(takes)
        self._turns = 0

    def start(
        self, request: Request, timeout: float | None
    ) -> Callable[[], Answer]:
        if not self._takes:
            raise LookupError("the recording has no more answers")
        take = self._takes[0]
        if take.request != request.digest:
            raise ValueError(
                f"the request at turn {self._turns + 1} differs from the one recorded"
            )
        self._takes.pop(0)
        self._turns += 1
        return lambda: Answer(raw=take.response, usage=take.usage)


@dataclass(frozen=True)
class ApiBudget:
    """What one ask may use: the task's ledger, and the event that asks.

    Each ask has an event of its own, as each booked call has: one event id
    used twice cannot be told apart in the ledger afterwards.
    """

    ledger: Ledger
    charge: Charge


@dataclass(frozen=True, kw_only=True)
class RecordedDecision:
    """One ask as it happened.

    ``outcome`` is ``ANSWERED`` when the model's answer came in time; then
    ``decision`` is what R07 made of it. ``NOT_BOOKED`` is a task that could
    not pay for the call, ``NOT_STARTED`` one whose time ran out before the
    call was launched, ``TIMED_OUT`` a call launched whose answer did not
    come in time, ``EXPIRED`` an answer that did not come before the task's
    time ran out, and ``FAILED`` a request that could not be started, broke,
    or answered something that is not an answer. ``state`` is how the ledger
    closed the call, and ``seconds`` how long it took, as the ledger timed it.
    """

    outcome: Outcome
    reason: str
    state: State
    frozen: str
    request: Request
    response: str | None
    decision: ProgramRequest | None
    usage: Mapping[str, int]
    seconds: float
    event_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "usage", _usage(self.usage))

    def sealed(self) -> dict[str, object]:
        """This ask as plain data, to be archived."""
        asked = self.decision
        return {
            "outcome": self.outcome,
            "reason": self.reason,
            "state": self.state,
            "event_id": self.event_id,
            "seconds": self.seconds,
            "frozen": self.frozen,
            "usage": dict(self.usage),
            "request": {
                "digest": self.request.digest,
                **({"grammar": self.request.grammar} if self.request.grammar is not None else {}),
                "phase": self.request.phase,
                "messages": [
                    {"role": message.role, "content": message.content}
                    for message in self.request.messages
                ],
            },
            "response": self.response,
            "decision": None if asked is None else _sealed(asked),
        }


def _sealed(asked: ProgramRequest) -> dict[str, object]:
    """A request of R07 as plain data: what was asked, with its basis if it edits."""
    program = asked.program
    basis = None if program is None else program.basis
    return {
        "kind": asked.kind,
        "part": asked.part,
        "reason": asked.reason,
        "submit": asked.submit,
        "references": list(asked.references),
        "program": None
        if program is None
        else {
            "source": program.source,
            "basis": None
            if basis is None
            else {
                "target": basis.target,
                "checkpoint": basis.checkpoint,
                "parameters": dict(basis.parameters),
                "expected": basis.expected,
                "recheck": list(basis.recheck),
            },
        },
    }


class _Unstarted(Exception):
    """Why a request could not be started, in words the ledger may keep."""


def _launching(
    session: Session, request: Request, timeout: float | None, deadline: float | None
) -> Callable[[], Answer]:
    """Start the request at the service.

    The ledger keeps a service's own words when a launch fails, so what it
    says of the failure is cut clear of secrets first.
    """
    try:
        if isinstance(session.service, DeadlineService):
            return session.service.start_until(request, deadline)
        return session.service.start(request, timeout)
    except (Exception, SystemExit) as wrong:
        raise _Unstarted(_hide(_said(wrong), session._secrets)) from wrong


def _native_decision(raw: str, shown: str) -> ProgramRequest:
    """Enforce the one-edit language locally on a stateless native chat reply."""
    if len(raw.encode()) > 2048:
        raise ValueError("overlong Wide decision")
    fields = json.loads(raw, object_pairs_hook=unique_fields)
    request = decode(fields, phase="act")
    if request.kind == "stop" and set(fields) == {"stop"} and len(fields["stop"]) <= 130:
        return request
    program = request.program
    if (request.kind != "edit" or program is None or program.basis is None
            or set(fields) != {"program", "edit", "references", "submit"}):
        raise ValueError("expected a single Wide edit or stop")
    view = json.loads(shown, object_pairs_hook=unique_fields)
    references = _visible_references(view)
    if len(request.references) > len(references) or not set(request.references).issubset(references):
        raise ValueError("unavailable reference")
    source = program.source
    match = re.fullmatch(
        r"""edit\(\s*(['"])([^'"\\\r\n]+)\1,\s*(['"])(translate_x|move_left|move_right)\3,\s*(-?[1-9][0-9]*)\s*\)\nverify\(\)""",
        source,
    )
    if not match:
        raise ValueError("expected a literal edit and verify")
    role, action, delta = match[2], match[4], int(match[5])
    obj, = (item for item in view["objects"] if item["role"] == role)
    actions = set(obj["actions"])
    if "move_edge" in actions:
        actions.update(("move_left", "move_right"))
    constraints = view["endpoint_constraints"]
    if (constraints["status"] != "known" or obj["protected"] is not False
            or action not in actions or abs(delta) > view["max_delta"]
            or program.basis.target not in view["targets"]
            or set(program.basis.parameters) != {role + ".delta"}):
        raise ValueError("unavailable Wide action")
    low, high = constraints["delta_bounds"][role][action]
    slope = _opening_direction(view, role, action)
    if slope is not None and slope * delta <= 0:
        raise ValueError("non-opening edge")
    basis = program.basis
    if (not 1 <= len(basis.recheck) <= 4 or any(len(text) > 130 for text in
            (basis.checkpoint, basis.expected, *basis.parameters.values(), *basis.recheck))):
        raise ValueError("overlong basis")
    if not low <= delta <= high:
        raise ValueError("endpoint violation")
    return request


def ask(
    session: Session,
    visible_input: str,
    budget: ApiBudget,
    *,
    phase: Phase = "act",
) -> RecordedDecision:
    """Ask the model for one decision, and record what came of it.

    The call is booked against the ``api`` quota of ``budget.ledger``, under
    the event of ``budget.charge``. Nothing a service does makes this raise;
    an interrupt of the host is raised on, after the ledger is told the call
    ended. A wrong phase or visible input, or a budget of another task, is
    the caller's error, and is refused before anything is booked.
    """
    request = session.request_for(visible_input, phase)
    charge = replace(budget.charge, resource="api", input_digest=request.digest)
    secrets = session._secrets
    task = (charge.run_id, charge.task_id)
    if session._task is not None and session._task != task:
        raise ValueError(
            f"this session asks for task {'/'.join(session._task)}, "
            f"not for task {'/'.join(task)}"
        )
    session._task = task
    failed_usage: Mapping[str, int] = {}

    def done(
        outcome: Outcome,
        reason: str,
        answer: Answer | None = None,
        decision: ProgramRequest | None = None,
    ) -> RecordedDecision:
        if (outcome != "ANSWERED" or decision is None or decision.kind == "refused") and isinstance(
            session.service, DeadlineService
        ):
            session.service.cancel_pending()
        seconds, state = _spent(budget.ledger, charge)
        result = RecordedDecision(
            outcome=outcome,
            reason=_hide(reason, secrets),
            state=state,
            frozen=session.frozen.digest,
            request=request,
            response=None if answer is None else answer.raw,
            decision=decision,
            usage=failed_usage if answer is None else answer.usage,
            seconds=seconds,
            event_id=charge.event_id,
        )
        session._last_decision = result
        return result

    try:
        permit = reserve(budget.ledger, charge)
    except BudgetExhausted as exc:
        return done("NOT_BOOKED", f"the task cannot pay for this call: {exc}")
    try:
        waiting = permit.start(lambda timeout: _launching(session, request, timeout, permit.deadline))
    except BudgetExhausted as exc:
        return done("NOT_STARTED", f"the task ran out of time before this call: {exc}")
    except Exception as wrong:
        return done("FAILED", f"the request could not be started: {wrong}")
    try:
        found = waiting()
    except TimeoutError as wrong:
        if isinstance(wrong, LateAnswer):
            failed_usage = wrong.usage
        if budget.ledger.remaining_seconds <= 0:
            # The task's time was the shorter limit: the ledger says so.
            permit.fail("time exhausted")
            return done(
                "EXPIRED",
                f"the task ran out of time before the answer came: {_said(wrong)}",
            )
        permit.fail("request timeout")
        return done("TIMED_OUT", f"the request timed out: {_said(wrong)}")
    except (Exception, SystemExit) as wrong:
        if isinstance(wrong, RejectedAnswer):
            failed_usage = wrong.usage
        said = _hide(_said(wrong), secrets)
        permit.fail(said)
        return done("FAILED", f"the request failed: {said}")
    except BaseException as wrong:
        # The host's interrupt is not swallowed, but the call it ended is booked.
        permit.fail(f"interrupted: {type(wrong).__name__}")
        raise
    if not isinstance(found, Answer):
        permit.fail(_UNANSWERED)
        return done("FAILED", _UNANSWERED)
    failed_usage = found.usage
    try:
        answer = Answer(raw=redact_reply(found.raw, secrets), usage=found.usage)
        if session.frozen.route == LMSTUDIO_ROUTE:
            if phase != "act":
                raise ValueError("native Wide only supports act")
            decision = _native_decision(answer.raw, request.messages[-1].content)
        else:
            decision = _decided(answer.raw, phase)
    except Exception as wrong:
        said = _hide(_said(wrong), secrets)
        permit.fail(said)
        return done("FAILED", f"the answer could not be read: {said}")
    try:
        permit.complete()
    except BudgetExhausted as exc:
        if budget.ledger.remaining_seconds > 0:
            return done("TIMED_OUT", f"the request ran out of time: {exc}", answer)
        return done(
            "EXPIRED",
            f"the task ran out of time before the answer came: {exc}",
            answer,
        )
    session._turns.append(Turn(shown=request.messages[-1].content, response=answer.raw))
    session._takes.append(
        Take(request=request.digest, response=answer.raw, usage=answer.usage)
    )
    return done("ANSWERED", "", answer, decision)


def _spent(ledger: Ledger, charge: Charge) -> tuple[float, State]:
    """How long this ask took and how the ledger closed it: its last transition."""
    spent = [event for event in ledger.events if event.request == charge]
    if not spent:
        return 0.0, "denied"
    return spent[-1].elapsed_seconds, spent[-1].state


def _decided(raw: str, phase: Phase) -> ProgramRequest:
    """What R07 makes of an answer; text that is not JSON is refused there too."""
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as wrong:
        return ProgramRequest(
            kind="refused",
            part="response",
            reason=f"response is not JSON: {wrong}",
            program=None,
            references=(),
            submit=False,
        )
    return decode(body, phase)


class SessionActor:
    """The repair-loop Actor over one model Session (R10 ``ask``).

    The session carries the frozen route and the visible history; every call
    books one API charge in the caller's ledger through ``ask``.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    def __call__(
        self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act"
    ) -> RecordedDecision:
        return ask(self.session, visible_input, budget, phase=phase)
