"""L06: idempotent identity of the original commit request."""

import dataclasses
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

from rsi_eda.memory.learn import Proposal

_EVENT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SCHEMA = "rsi-eda-request-v1"
_TRANSIENT_KEYS = frozenset(
    {
        "calls",
        "budget",
        "publish_request",
        "admitted",
        "temporary_base",
        "temporary_base_commit",
        "candidate_manifest_sha256",
        "candidate_manifest",
        "retry_attempt",
        "retry_seq",
    }
)


@dataclass(frozen=True)
class RequestIdentity:
    event_id: str
    request_digest: str
    original_base: str


class RequestConflict(ValueError):
    """A substantively changed request reused the original event id."""


def _plain(value: object) -> object:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise ValueError(
        f"unsupported value in canonical request payload: {type(value).__name__}"
    )


def canonical_bytes(value: object) -> bytes:
    plain = _plain(value)
    return json.dumps(
        plain,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def canonical_digest(value: object) -> str:
    return sha256(canonical_bytes(value)).hexdigest()


def _intent(proposal: Proposal | Mapping[str, object]) -> dict[str, object]:
    plain = _plain(proposal)
    if not isinstance(plain, dict):
        raise ValueError("proposal must serialize to an object")
    typed = {str(key): item for key, item in plain.items()}
    return {key: item for key, item in typed.items() if key not in _TRANSIENT_KEYS}


def identify_request(
    event_id: str,
    proposal: Proposal | Mapping[str, object],
    original_base: str,
    evidence: object,
    *,
    previous: RequestIdentity | None = None,
) -> RequestIdentity:
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        raise ValueError("invalid event id")
    if not isinstance(original_base, str) or not original_base.strip():
        raise ValueError("original base is required")
    intent = _intent(proposal)
    skills = intent.get("skill_refs", [])
    payload = {
        "schema": _SCHEMA,
        "intent": intent,
        "original_base": original_base,
        "evidence": _plain(evidence),
        "skills": skills,
    }
    digest = canonical_digest(payload)
    if (
        previous is not None
        and previous.request_digest != digest
        and previous.event_id == event_id
    ):
        raise RequestConflict(
            f"event {event_id} already identifies a different request; "
            "a substantive change requires a new linked event id"
        )
    return RequestIdentity(
        event_id=event_id, request_digest=digest, original_base=original_base
    )
