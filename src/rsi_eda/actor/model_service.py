"""Single-use Wide service for an operator-owned, loopback-only chat server."""
import http.client
import json
import re
import math
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Literal

from rsi_eda.actor.session import (
    WIDE_GBNF, WIDE_PROMPT, WIDE_ROUTE, Answer, Frozen, LateAnswer, Message, RejectedAnswer, Request, Session, redact_reply,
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


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("ambiguous local reply")
    return data


class LocalService:
    """One operator-approved request. The driver verifies assets and consumes the run slot."""

    def __init__(self, route: LocalRoute, approval: Approval, *, secret: str = "") -> None:
        self.route = route
        self.approval = approval
        self._secret = secret
        self._task: str | None = None
        self._guard = threading.Lock()
        self._used = False
        self.started = False
        self.usage: dict[str, int] = {}
        self.received: str | None = None
        self.receipt: TransportReceipt | None = None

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
        route, approval = self.route, self.approval
        shown = request.messages[-1].content
        if (not timeout or timeout <= 0 or not math.isfinite(timeout)
                or not request.grammar or request.digest != approval.request_digest or request != route.request(shown)
                or approval.manifest != approval.user or approval.manifest != approval.s0
                or not re.fullmatch("[0-9a-f]{64}", approval.manifest)):
            raise ValueError("unapproved local request")
        request.check_wide_secrets((self._secret,) if self._secret else ())
        visible = json.loads(shown)
        if (not self._task or visible.get("mode") != "wide" or visible.get("task_id") != self._task):
            raise ValueError("wrong local task")
        with self._guard:
            if self._used:
                raise ValueError("already consumed")
            self._used = True
        body = json.dumps({
            "grammar": request.grammar,
            "model": route.model, "messages": [asdict(m) for m in request.messages],
            "temperature": 0, "seed": route.seed, "max_tokens": route.max_tokens, "stream": False,
        }).encode()

        cleanup_failed = False

        def close(release: Callable[[], None]) -> None:
            # Cleanup must never rewrite a launch, deadline, response or charge.
            nonlocal cleanup_failed
            try:
                release()
            except Exception:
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
        deadline = started_at + timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record("prepare", expired=True)
            raise TimeoutError("preparation deadline")
        conn = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", route.port, timeout=remaining)
            conn.connect()
            if not conn.sock or time.monotonic() >= deadline:
                raise TimeoutError("connection deadline")
        except Exception as exc:
            if conn:
                close(conn.close)
            record("connect", expired=isinstance(exc, TimeoutError) or time.monotonic() >= deadline)
            raise ConnectionError("local connect failure") from None
        stream = conn.sock

        def expire() -> None:
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(max(0, deadline - time.monotonic()), expire)
        timer.daemon = True
        timer.start()
        if time.monotonic() >= deadline:
            timer.cancel()
            close(conn.close)
            record("connect", expired=True)
            raise ConnectionError("expired before launch")
        self.started = True
        send_error: Exception | None = None
        try:
            conn.request("POST", "/v1/chat/completions", body, headers=headers)
        except Exception as exc:
            # A write may have reached the server. Never issue it a second time.
            send_error = exc
            timer.cancel()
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
                response = conn.getresponse()
                try:
                    status = response.status
                    if status != 200:
                        stage = "http"
                        raise ValueError("local service rejected request")
                    expected = response.length
                    raw = response.read(262145)
                    # Bounded HTTPResponse.read may silently return a short prefix at EOF.
                    if isinstance(expected, int) and len(raw) < min(expected, 262145):
                        raise ConnectionError("incomplete local response")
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
                finally:
                    close(response.close)
            except Exception as exc:
                now = time.monotonic()
                expired = isinstance(exc, TimeoutError) or now >= deadline
                record(stage, status, expired=expired)
                if expired:
                    raise LateAnswer(self.usage) from None
                raise RejectedAnswer(f"local {stage} failure (HTTP {status})", self.usage) from None
            finally:
                timer.cancel()
                if send_error is None:
                    close(conn.close)
        return wait

    def _parse(self, raw: bytes) -> Answer | None:
        data = json.loads(raw, object_pairs_hook=_unique_fields)
        counts = data.get("usage")
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(counts, dict) and all(type(counts.get(k)) is int and counts[k] >= 0 for k in fields):
            if counts["total_tokens"] == counts["prompt_tokens"] + counts["completion_tokens"]:
                self.usage = {k: counts[k] for k in fields}
        choices = data["choices"]
        content = choices[0]["message"]["content"]
        if type(content) is not str:
            raise ValueError("missing message")
        self.received = redact_reply(content, (self._secret,) if self._secret else ())
        if data.get("error") is not None:
            raise ValueError("conflicting local service error")
        if data["model"] != self.route.model or len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError("model or answer mismatch")
        if not self.usage or self.usage["completion_tokens"] > self.route.max_tokens:
            return None
        return Answer(raw=self.received, usage=self.usage)
