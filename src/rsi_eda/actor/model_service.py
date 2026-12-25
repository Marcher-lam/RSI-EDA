"""Single-use Wide service for an operator-owned, loopback-only chat server."""
import http.client
import json
import re
import math
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from rsi_eda.actor.session import (
    WIDE_PROMPT, Answer, Frozen, LateAnswer, Message, RejectedAnswer, Request, Session, redact_reply,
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
        return Frozen(route="loopback-chat-v1", prompt=WIDE_PROMPT, parameters={
            **asdict(self), "temperature": 0, "stream": False, "retention": "local-only",
        })

    def request(self, visible: str) -> Request:
        return Request(frozen=self.frozen.digest, phase="act", messages=(
            Message(role="system", content=WIDE_PROMPT), Message(role="user", content=visible),
        ))


@dataclass(frozen=True)
class Approval:
    """Trusted operator supplies independently approved manifest and exact request digests."""
    manifest: str
    user: str
    s0: str
    request_digest: str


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
                or request.digest != approval.request_digest or request != route.request(shown)
                or approval.manifest != approval.user or approval.manifest != approval.s0
                or not re.fullmatch("[0-9a-f]{64}", approval.manifest)):
            raise ValueError("unapproved local request")
        visible = json.loads(shown)
        if (not self._task or visible.get("mode") != "wide" or visible.get("task_id") != self._task):
            raise ValueError("wrong local task")
        with self._guard:
            if self._used:
                raise ValueError("already consumed")
            self._used = True
        body = json.dumps({
            "model": route.model, "messages": [asdict(m) for m in request.messages],
            "temperature": 0, "seed": route.seed, "max_tokens": route.max_tokens, "stream": False,
        }).encode()
        if len(body) > 262144:
            raise ValueError("request too large")
        headers = {"Content-Type": "application/json"}
        if self._secret:
            headers["Authorization"] = "Bearer " + self._secret
        deadline = started_at + timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("preparation deadline")
        conn = http.client.HTTPConnection("127.0.0.1", route.port, timeout=remaining)
        try:
            conn.connect()
            if not conn.sock or time.monotonic() >= deadline:
                raise TimeoutError("connection deadline")
        except Exception:
            conn.close()
            raise ConnectionError("local launch failed") from None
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
            conn.close()
            raise ConnectionError("expired before launch")
        self.started = True
        send_error: Exception | None = None
        try:
            conn.request("POST", "/v1/chat/completions", body, headers=headers)
        except Exception as exc:
            # A write may have reached the server. Never issue it a second time.
            send_error = exc
            timer.cancel()
            conn.close()
        consumed = False

        def wait() -> Answer:
            nonlocal consumed
            with self._guard:
                if consumed:
                    raise ValueError("response handle consumed")
                consumed = True
            try:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if send_error:
                    raise send_error
                response = conn.getresponse()
                try:
                    if response.status != 200:
                        raise ValueError("local service rejected request")
                    raw = response.read(262145)
                    if len(raw) > 262144:
                        raise ValueError("oversized response")
                    result = self._parse(raw)
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    return result
                finally:
                    response.close()
            except Exception as exc:
                if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                    raise LateAnswer(self.usage) from None
                raise RejectedAnswer("invalid local reply or transport failure", self.usage) from None
            finally:
                timer.cancel()
                conn.close()
        return wait

    def _parse(self, raw: bytes) -> Answer:
        data = json.loads(raw)
        usage = {k: data["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if (any(type(v) is not int or v < 0 for v in usage.values())
                or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
            raise ValueError("bad usage")
        self.usage = usage
        content = data["choices"][0]["message"]["content"]
        if type(content) is not str:
            raise ValueError("missing message")
        self.received = redact_reply(content, (self._secret,) if self._secret else ())
        if (data["model"] != self.route.model or len(data["choices"]) != 1
                or data["choices"][0]["finish_reason"] != "stop"
                or usage["completion_tokens"] > self.route.max_tokens):
            raise ValueError("model, budget or answer mismatch")
        return Answer(raw=self.received, usage=usage)
