"""Single-use Wide chat with distinct loopback and external approval scopes."""
import http.client
import json
import re
import math
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

from rsi_eda.actor.session import (
    DEEPSEEK_ROUTE, FLASH_TASK_PROMPT, WIDE_GBNF, WIDE_PROMPT, WIDE_ROUTE, Answer, Frozen, LateAnswer, Message,
    RejectedAnswer, Request, Session, redact_reply, unique_fields,
)


@dataclass(frozen=True)
class LocalRoute:
    model: str
    weights_sha256: str
    server_sha256: str
    port: int
    max_tokens: int
    seed: int

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", self.model)
                or not all(re.fullmatch("[0-9a-f]{64}", d) for d in (self.weights_sha256, self.server_sha256))
                or type(self.port) is not int or not 1024 <= self.port <= 65535
                or type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 4096
                or type(self.seed) is not int or not 0 <= self.seed < 2**31):
            raise ValueError("invalid local model route")

    @property
    def frozen(self) -> Frozen:
        return Frozen(route=WIDE_ROUTE, prompt=WIDE_PROMPT, parameters={
            "grammar_rules": WIDE_GBNF,
            **asdict(self), "temperature": 0, "stream": False, "retention": "local-only",
        })

    def request(self, visible: str) -> Request:
        return self.frozen.request((
            Message(role="system", content=WIDE_PROMPT), Message(role="user", content=visible),
        ), "act")


@dataclass(frozen=True)
class Approval:
    """Trusted operator supplies independently approved manifest and exact request digests."""
    manifest: str
    user: str
    s0: str
    request_digest: str


@dataclass(frozen=True)
class DeepSeekApproval(Approval):
    """Both signers explicitly approved external disclosure of this exact request."""


_FLASH_HOST = "api.deepseek.com"
_FLASH_PATH = "/chat/completions"
_FLASH_PROMPT = FLASH_TASK_PROMPT + """
For a proposal use this JSON shape. Replace placeholders with your own evidence.
{"program":"Python source","edit":{"target":"exact listed target","checkpoint":"measurement",
"parameters":{"<role>.delta":"justification"},"expected":"effect","recheck":["relation"]},
"references":[],"submit":true}
references is an array of visible IDs. submit may be true or false.
"""


@dataclass(frozen=True)
class DeepSeekRoute:
    max_tokens: int
    model: str = field(default="deepseek-flash", init=False)

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 4096:
            raise ValueError("invalid DeepSeek token limit")

    @property
    def options(self) -> dict[str, object]:
        return {**asdict(self), "stream": False, "thinking": "disabled", "response_format": "json_object"}

    @property
    def frozen(self) -> Frozen:
        return Frozen(route=DEEPSEEK_ROUTE, prompt=_FLASH_PROMPT, parameters={
            **self.options, "endpoint": f"https://{_FLASH_HOST}{_FLASH_PATH}", "retention": "external-provider",
        })

    def request(self, visible: str) -> Request:
        return self.frozen.request((
            Message(role="system", content=_FLASH_PROMPT), Message(role="user", content=visible),
        ), "act")


Stage = Literal["prepare", "connect", "send", "receive", "http", "protocol", "usage", "complete"]


@dataclass(frozen=True)
class TransportReceipt:
    """Client observation only. Missing usage never implies a zero-token reply."""
    stage: Stage
    http_status: int | None
    started: bool
    timed_out: bool
    elapsed_seconds: float
    usage_known: bool
    cleanup_failed: bool


def _left(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("external deadline")
    return remaining


def _connect_until(conn: http.client.HTTPSConnection, deadline: float, fail: Callable[[], None]) -> None:
    """Only connect in the helper. A late resolver can never send a request."""
    def dial(address: tuple[str, int], timeout: float, source: object) -> socket.socket:
        if address != (_FLASH_HOST, 443) or source is not None:
            raise ValueError("external destination")
        _left(deadline)
        for family, kind, proto, _, target in socket.getaddrinfo(*address, 0, socket.SOCK_STREAM):
            _left(deadline)
            stream = socket.socket(family, kind, proto)
            try:
                stream.settimeout(_left(deadline))
                stream.connect(target)
                # HTTPSConnection wraps this socket immediately after dial.
                stream.settimeout(_left(deadline))
                return stream
            except OSError:
                stream.close()
        _left(deadline)
        raise ConnectionError("no reachable address")

    # CPython's HTTPConnection uses this instance hook for the TCP leg.
    setattr(conn, "_create_connection", dial)
    finished = threading.Event()
    errors: list[BaseException] = []

    def connect() -> None:
        try:
            _left(deadline)
            conn.connect()
            _left(deadline)
        except BaseException as exc:
            fail()
            errors.append(exc)
            if time.monotonic() >= deadline:
                conn.close()
        finally:
            finished.set()

    threading.Thread(target=connect, daemon=True, name="flash-connect").start()
    if not finished.wait(_left(deadline)):
        raise TimeoutError("external connection deadline")
    if errors:
        raise errors[0]


FLASH_INPUT_LIMIT = 16_384


class DispatchGate:
    """A batch shares only this bit. Entering POST commits one request to launch."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failed = False

    def fail(self) -> None:
        with self._lock:
            self._failed = True

    def admit(self, deadline: float) -> None:
        with self._lock:
            _left(deadline)
            if self._failed:
                raise ConnectionError("batch closed before launch")


class _ChatService:
    """One operator-approved request. The driver verifies assets and consumes the run slot."""

    def __init__(self, route: LocalRoute | DeepSeekRoute, approval: Approval, *, secret: str) -> None:
        self._route = route
        self._approval = approval
        self._secret = secret
        self._task: str | None = None
        self._guard = threading.Lock()
        self._used = False
        self._gate = DispatchGate()
        self._input_limit: int | None = None
        self.started = False
        self.usage: dict[str, int] = {}
        self.received: str | None = None
        self.receipt: TransportReceipt | None = None

    @property
    def route(self) -> LocalRoute | DeepSeekRoute:
        return self._route

    @property
    def approval(self) -> Approval:
        return self._approval

    def session(self, run: str, task: str) -> Session:
        with self._guard:
            if self._task is not None or not run.strip() or not task.strip():
                raise ValueError("one session per task")
            self._task = task
        config = self.route.frozen
        return Session(self, config.route, config.prompt, parameters=config.parameters,
                       secrets=[self._secret] if self._secret else [], task=(run, task))

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        started_at = time.monotonic()
        if not timeout or timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("invalid request timeout")
        return self._launch(request, started_at, started_at + timeout)

    def _launch(self, request: Request, started_at: float, deadline: float) -> Callable[[], Answer]:
        route, approval = self.route, self.approval
        provider = "DeepSeek" if isinstance(route, DeepSeekRoute) else "local"
        shown = request.messages[-1].content
        if ((isinstance(route, LocalRoute) and not request.grammar)
                or request.digest != approval.request_digest or request != route.request(shown)
                or approval.manifest != approval.user or approval.manifest != approval.s0
                or not re.fullmatch("[0-9a-f]{64}", approval.manifest)):
            raise ValueError(f"unapproved {provider} request")
        external = isinstance(route, DeepSeekRoute)
        request.check_wide_secrets((self._secret,) if self._secret else (), external=external)
        visible = json.loads(shown)
        if (not self._task or visible.get("mode") != "wide" or visible.get("task_id") != self._task):
            raise ValueError(f"wrong {provider} task")
        with self._guard:
            if self._used:
                raise ValueError("already consumed")
            self._used = True
        if isinstance(route, DeepSeekRoute):
            options = route.options
            for name in ("thinking", "response_format"):
                options[name] = {"type": options[name]}
            path = _FLASH_PATH
        else:
            options = {"grammar": request.grammar, "model": route.model, "temperature": 0,
                       "seed": route.seed, "max_tokens": route.max_tokens, "stream": False}
            path = "/v1/chat/completions"
        body = json.dumps({**options, "messages": [asdict(m) for m in request.messages]}).encode()

        cleanup_failed = False

        def close(release: Callable[[], None]) -> None:
            # Cleanup must never rewrite a launch, deadline, response or charge.
            nonlocal cleanup_failed
            try:
                release()
            except Exception:
                self._gate.fail()
                cleanup_failed = True
                if self.receipt:
                    self.receipt = replace(self.receipt, cleanup_failed=True)

        def record(stage: Stage, status: int | None = None, *, expired: bool = False) -> None:
            self.receipt = TransportReceipt(stage, status, self.started, expired,
                                            time.monotonic() - started_at, bool(self.usage), cleanup_failed)

        if len(body) > 262144:
            record("prepare")
            raise ValueError("request too large")
        headers = {"Content-Type": "application/json"}
        if self._secret:
            headers["Authorization"] = "Bearer " + self._secret
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record("prepare", expired=True)
            raise TimeoutError("preparation deadline")
        conn: http.client.HTTPConnection | None = None
        try:
            if isinstance(route, DeepSeekRoute):
                self._gate.admit(deadline)
                conn = http.client.HTTPSConnection(_FLASH_HOST, timeout=_left(deadline))
                setattr(conn, "_rsi_deadline", deadline)
                _connect_until(conn, deadline, self._gate.fail)
            else:
                conn = http.client.HTTPConnection("127.0.0.1", route.port, timeout=remaining)
                conn.connect()
            if not conn.sock or time.monotonic() >= deadline:
                raise TimeoutError("connection deadline")
        except Exception as exc:
            self._gate.fail()
            if conn:
                close(conn.close)
            record("connect", expired=isinstance(exc, TimeoutError) or time.monotonic() >= deadline)
            raise ConnectionError(f"{provider} connect failure") from None
        stream = conn.sock

        def expire() -> None:
            self._gate.fail()
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        stopped = threading.Event()

        def watchdog() -> None:
            if not stopped.wait(max(0, deadline - time.monotonic())):
                expire()

        try:
            threading.Thread(target=watchdog, daemon=True, name="request-deadline").start()
            if external:
                stream.settimeout(_left(deadline))
            # This gate, immediately before entering request(), is the launch boundary.
            self._gate.admit(deadline)
        except Exception as exc:
            self._gate.fail()
            stopped.set()
            close(conn.close)
            record("connect", expired=isinstance(exc, TimeoutError))
            raise ConnectionError("closed before launch") from None
        self.started = True
        send_error: Exception | None = None
        try:
            conn.request("POST", path, body, headers=headers)
        except Exception as exc:
            # A write may have reached the server. Never issue it a second time.
            self._gate.fail()
            send_error = exc
            stopped.set()
            close(conn.close)
        consumed = False

        def wait() -> Answer:
            nonlocal consumed
            with self._guard:
                if consumed:
                    raise ValueError("response handle consumed")
                consumed = True
            stage: Stage = "send" if send_error else "receive"
            status: int | None = None
            try:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if send_error:
                    raise send_error
                if external:
                    stream.settimeout(_left(deadline))
                response = conn.getresponse()
                try:
                    status = response.status
                    if status != 200:
                        self._gate.fail()
                        stage = "http"
                        raise ValueError(f"{provider} service rejected request")
                    expected = response.length
                    raw = response.read(262145)
                    # Bounded HTTPResponse.read may silently return a short prefix at EOF.
                    if isinstance(expected, int) and len(raw) < min(expected, 262145):
                        raise ConnectionError(f"incomplete {provider} response")
                    stage = "protocol"
                    if len(raw) > 262144:
                        raise ValueError("oversized response")
                    result = self._parse(raw)
                    if result is None:
                        stage = "usage"
                        raise ValueError("missing or inconsistent usage")
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    record("complete", status)
                    return result
                except BaseException:
                    self._gate.fail()
                    raise
                finally:
                    close(response.close)
            except Exception as exc:
                self._gate.fail()
                now = time.monotonic()
                expired = isinstance(exc, TimeoutError) or now >= deadline
                record(stage, status, expired=expired)
                if expired:
                    raise LateAnswer(self.usage) from None
                raise RejectedAnswer(f"{provider} {stage} failure (HTTP {status})", self.usage) from None
            finally:
                stopped.set()
                if send_error is None:
                    close(conn.close)
        return wait

    def _parse(self, raw: bytes) -> Answer | None:
        data = json.loads(raw, object_pairs_hook=unique_fields)
        counts = data.get("usage")
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(counts, dict) and all(type(counts.get(k)) is int and counts[k] >= 0 for k in fields):
            if counts["total_tokens"] == counts["prompt_tokens"] + counts["completion_tokens"]:
                self.usage = {k: counts[k] for k in fields}
                cache = ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens")
                if isinstance(self.route, DeepSeekRoute) and any(k in counts for k in cache):
                    if (not all(type(counts.get(k)) is int and counts[k] >= 0 for k in cache)
                            or sum(counts[k] for k in cache) != counts["prompt_tokens"]):
                        return None
                    self.usage.update({k: counts[k] for k in cache})
        choices = data["choices"]
        content = choices[0]["message"]["content"]
        if type(content) is not str:
            raise ValueError("missing message")
        safe = redact_reply(content, (self._secret,) if self._secret else ())
        if isinstance(self.route, DeepSeekRoute):
            message = choices[0]["message"]
            if (message.get("role") != "assistant" or message.get("tool_calls")
                    or message.get("function_call") or message.get("refusal")
                    or safe != content or not isinstance(json.loads(content, object_pairs_hook=unique_fields), dict)):
                raise ValueError("invalid external content")
        self.received = safe
        if data.get("error") is not None:
            raise ValueError("conflicting service error")
        if data["model"] != self.route.model or len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError("model or answer mismatch")
        if (not self.usage or self.usage["completion_tokens"] > self.route.max_tokens
                or (self._input_limit is not None and self.usage["prompt_tokens"] > self._input_limit)):
            return None
        return Answer(raw=self.received, usage=self.usage)


class LocalService(_ChatService):
    def __init__(self, route: LocalRoute, approval: Approval, *, secret: str = "") -> None:
        if type(route) is not LocalRoute or type(approval) is not Approval:
            raise ValueError("local route and approvals required")
        super().__init__(route, approval, secret=secret)


class DeepSeekService(_ChatService):
    def start_until(self, request: Request, deadline: float | None) -> Callable[[], Answer]:
        if deadline is None or not math.isfinite(deadline):
            raise ValueError("missing external deadline")
        return self._launch(request, time.monotonic(), deadline)

    def cancel_pending(self) -> None:
        self._gate.fail()

    def __init__(self, route: DeepSeekRoute, approval: DeepSeekApproval, *, secret: str,
                 gate: DispatchGate | None = None, input_limit: int = FLASH_INPUT_LIMIT) -> None:
        if type(route) is not DeepSeekRoute or type(approval) is not DeepSeekApproval:
            raise ValueError("external route and approvals required")
        if not isinstance(secret, str) or not re.fullmatch(r"[!-~]+", secret):
            raise ValueError("invalid external credential")
        super().__init__(route, approval, secret=secret)
        if type(input_limit) is not int or not 0 < input_limit <= FLASH_INPUT_LIMIT:
            raise ValueError("invalid input ceiling")
        self._input_limit = input_limit
        if gate is not None:
            self._gate = gate
