"""Single-use Wide model requests with distinct loopback and external approval scopes."""
import http.client
import json
import re
import math
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Literal, NoReturn

from rsi_eda.actor.session import (
    DEEPSEEK_EXPLORE_ROUTE, DEEPSEEK_REPAIR_ROUTE, DEEPSEEK_ROUTE, FLASH_TASK_PROMPT,
    LMSTUDIO_PROMPT, LMSTUDIO_ROUTE, PROMPT, WIDE_GBNF, WIDE_PROMPT, WIDE_ROUTE, Answer, Frozen,
    LateAnswer, Message, RejectedAnswer, Request, Session, lmstudio_format, redact_reply,
    unique_fields,
)


LMSTUDIO_MODEL = "qwen3.5-9b-mlx"
LMSTUDIO_PORT = 1234
LMSTUDIO_PATH = "/v1/completions"
LMSTUDIO_ENDPOINT = f"http://127.0.0.1:{LMSTUDIO_PORT}{LMSTUDIO_PATH}"
LMSTUDIO_CONTEXT = 8192
LMSTUDIO_STOP = "<|im_end|>"
_TEMPLATE_CONTROL = re.compile(r"<\||\|>|</?(?:think|tool_call|tool_response)>")


def read_lmstudio(response: http.client.HTTPResponse, capture: Callable[[bytes], None]) -> bytes:
    """Bound and validate the complete local HTTP frame before accepting any message."""
    def require(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    lengths = response.headers.get_all("Content-Length", [])
    encodings = response.headers.get_all("Transfer-Encoding", [])
    if encodings:
        require(not lengths and len(encodings) == 1 and encodings[0].lower() == "chunked"
                and response.chunked, "ambiguous HTTP framing")
        # CPython tolerates EOF after a zero chunk and ignores the delimiter after
        # data chunks. The frozen local server needs neither extensions nor trailers.
        stream = response.fp
        if stream is None:
            raise ValueError("missing chunk stream")
        received = bytearray()
        try:
            while True:
                line = stream.readline(19)
                require(re.fullmatch(rb"[0-9a-fA-F]{1,16}\r\n", line) is not None,
                        "bad chunk header")
                count = int(line[:-2], 16)
                require(count <= 262144 - len(received), "overlong chunks")
                if not count:
                    require(stream.read(2) == b"\r\n", "missing chunk terminator")
                    return bytes(received)
                block = stream.read(count)
                received.extend(block)
                require(len(block) == count and stream.read(2) == b"\r\n",
                        "short or malformed chunk")
        finally:
            capture(bytes(received))
    require(len(lengths) == 1 and lengths[0].isascii() and lengths[0].isdigit(),
            "missing or conflicting length")
    size = int(lengths[0])
    require(0 <= size == response.length, "invalid response size")
    raw = response.read(min(size, 262145))
    capture(raw)
    if len(raw) != size or response.length != 0:
        raise ValueError("incomplete or oversized response")
    require(0 < size <= 262144, "invalid response size")
    return raw



def _check_lmstudio_limit(max_output_tokens: int) -> None:
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 4096:
        raise ValueError("invalid LM Studio token limit")


def _lmstudio_options(max_output_tokens: int) -> dict[str, object]:
    _check_lmstudio_limit(max_output_tokens)
    return {"model": LMSTUDIO_MODEL, "temperature": 0, "max_tokens": max_output_tokens, "stream": False}


def lmstudio_prompt(system_prompt: str, input_text: str) -> str:
    """Render the local Qwen template with the assistant's thinking block closed."""
    for text in (system_prompt, input_text):
        if type(text) is not str or not text.strip() or _TEMPLATE_CONTROL.search(text):
            raise ValueError("invalid LM Studio prompt text")
    return (f"<|im_start|>system\n{system_prompt}{LMSTUDIO_STOP}\n"
            f"<|im_start|>user\n{input_text}{LMSTUDIO_STOP}\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def lmstudio_payload(system_prompt: str, input_text: str, max_output_tokens: int) -> dict[str, object]:
    """The complete stateless request shared by Wide, Explore and preflight."""
    payload = {**_lmstudio_options(max_output_tokens), "prompt": lmstudio_prompt(system_prompt, input_text),
               "stop": [LMSTUDIO_STOP]}
    response_format = lmstudio_format(system_prompt, input_text)
    if response_format:
        payload["response_format"] = response_format
    return payload


def lmstudio_body(system_prompt: str, input_text: str, max_output_tokens: int) -> bytes:
    payload = lmstudio_payload(system_prompt, input_text, max_output_tokens)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()


class _LMStudioUsageError(RejectedAnswer):
    """Distinguish a usage rejection from a malformed message in the receipt."""


def _invalid_constant(value: str) -> NoReturn:
    raise ValueError("invalid JSON number")


def _lmstudio_envelope(raw: bytes) -> tuple[dict[str, object], dict[str, int]]:
    try:
        data = json.loads(raw.decode(), object_pairs_hook=unique_fields, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        raise RejectedAnswer("invalid LM Studio envelope", {}) from None
    if not isinstance(data, dict):
        raise RejectedAnswer("invalid LM Studio envelope", {})
    counts = data.get("usage")
    fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    if (not isinstance(counts, dict)
            or not all(type(counts.get(k)) is int and counts[k] >= 0 for k in fields)
            or counts["total_tokens"] != counts["prompt_tokens"] + counts["completion_tokens"]):
        raise _LMStudioUsageError("missing or inconsistent LM Studio usage", {})
    return data, {k: counts[k] for k in fields}


def lmstudio_usage(raw: bytes) -> dict[str, int]:
    """Recover only measured counts from a failed transmission or rejected message."""
    try:
        _, usage = _lmstudio_envelope(raw)
    except RejectedAnswer as failure:
        return dict(failure.usage)
    return usage


def parse_lmstudio(raw: bytes, max_output_tokens: int, *, actor: bool = False) -> Answer:
    """Require one complete JSON text. Only validated provider usage survives rejection."""
    _check_lmstudio_limit(max_output_tokens)
    data, usage = _lmstudio_envelope(raw)
    choices = data.get("choices")
    if (len(raw) > 262144 or set(data) - {"model", "object", "choices", "usage", "id", "created", "stats"}
            or data.get("model") != LMSTUDIO_MODEL or data.get("object") != "text_completion"
            or not isinstance(choices, list) or len(choices) != 1):
        raise RejectedAnswer("unexpected LM Studio response", usage)
    choice = choices[0]
    if (not isinstance(choice, dict) or set(choice) != {"index", "text", "logprobs", "finish_reason"}
            or type(choice["index"]) is not int or choice["index"] != 0 or choice["logprobs"] is not None
            or choice["finish_reason"] != "stop" or type(choice["text"]) is not str):
        raise RejectedAnswer("invalid or truncated LM Studio completion", usage)
    if (not 0 < usage["completion_tokens"] <= max_output_tokens
            or not 0 < usage["prompt_tokens"] <= LMSTUDIO_CONTEXT - max_output_tokens):
        raise _LMStudioUsageError("LM Studio count outside budget", usage)
    content = choice["text"]
    try:
        content.encode()
        decoded = json.loads(content, object_pairs_hook=unique_fields, parse_constant=_invalid_constant)
        if not isinstance(decoded, (dict, list)) or (actor and not isinstance(decoded, dict)):
            raise ValueError
    except (ValueError, RecursionError):
        raise RejectedAnswer("invalid LM Studio JSON message", usage) from None
    return Answer(raw=content, usage=usage)


@dataclass(frozen=True)
class LocalRoute:
    model: str
    weights_sha256: str
    server_sha256: str
    port: int
    max_tokens: int
    seed: int | None = None
    protocol: Literal["gbnf", "lmstudio"] = "gbnf"

    def __post_init__(self) -> None:
        if (not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", self.model)
                or not all(re.fullmatch("[0-9a-f]{64}", d) for d in (self.weights_sha256, self.server_sha256))
                or type(self.port) is not int or not 1024 <= self.port <= 65535
                or type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 4096):
            raise ValueError("invalid local model route")
        if self.protocol == "lmstudio":
            if self.model != LMSTUDIO_MODEL or self.port != LMSTUDIO_PORT or self.seed is not None:
                raise ValueError("invalid LM Studio route")
        elif self.protocol != "gbnf" or type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("invalid local model route")

    @property
    def frozen(self) -> Frozen:
        if self.protocol == "lmstudio":
            return Frozen(route=LMSTUDIO_ROUTE, prompt=LMSTUDIO_PROMPT, parameters={
                **_lmstudio_options(self.max_tokens), "weights_sha256": self.weights_sha256,
                "server_sha256": self.server_sha256, "endpoint": LMSTUDIO_ENDPOINT,
                "context": LMSTUDIO_CONTEXT, "retention": "local-only", "stop": (LMSTUDIO_STOP,),
                "template": "qwen3.5-no-thinking", "response_policy": "wide-edit-or-stop-v1",
            })
        # Keep existing GBNF approval and replay identities byte-for-byte stable.
        settings = asdict(self)
        del settings["protocol"]
        return Frozen(route=WIDE_ROUTE, prompt=WIDE_PROMPT, parameters={
            "grammar_rules": WIDE_GBNF,
            **settings, "temperature": 0, "stream": False, "retention": "local-only",
        })

    def request(self, visible: str) -> Request:
        return self.frozen.request((
            Message(role="system", content=self.frozen.prompt), Message(role="user", content=visible),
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


@dataclass(frozen=True)
class DeepSeekGrant:
    """Standing two-signer grant from one signed experiment registration.

    One grant covers a whole repair session; the service binds each request to
    its own digest when it is sent and keeps the manifest/user/s0 agreement.
    """

    manifest: str
    user: str
    s0: str


_FLASH_HOST = "api.deepseek.com"
_FLASH_PATH = "/chat/completions"
_FLASH_PROMPT = FLASH_TASK_PROMPT + """
For a proposal use exactly this JSON shape and no other fields anywhere:
{"program":"edit('ROLE', 'KIND', DELTA)\\nverify()","edit":{"target":"<exact listed target>",
"checkpoint":"<measurement>","parameters":{"<role>.delta":"<justification>"},
"expected":"<effect>","recheck":["<relation>"]},"references":[],"submit":true}
The response object has only these keys: stop, or program, edit, references and submit.
The edit object has only these five keys: target, checkpoint, parameters, expected, recheck.
references is an array of visible IDs. submit may be true or false.
A stop response carries only the stop reason string and no other field.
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


@dataclass(frozen=True)
class DeepSeekRepairRoute(DeepSeekRoute):
    """DeepSeek route frozen with the multi-turn repair-loop Actor prompt.

    Same model and request options as the Wide task route; the frozen prompt
    is the repair-loop protocol (R07/R08/R09) and a repair Session keeps its
    own visible history, so a request is not limited to two messages.
    """

    @property
    def frozen(self) -> Frozen:
        return Frozen(route=DEEPSEEK_REPAIR_ROUTE, prompt=PROMPT, parameters={
            **self.options, "endpoint": f"https://{_FLASH_HOST}{_FLASH_PATH}",
            "retention": "external-provider",
        })


_EXPLORE_PROMPT = """You propose Wide cells for one development batch. You have one response and no follow-up call.
Read the catalog in the visible JSON. Each catalog row names one rule and one restriction.
Use each listed catalog row exactly once, in either order. For each chosen row copy rule and
restriction exactly as listed and give a short relation word for the rule interaction.
Return one JSON object and nothing else: {"cells":[{"rule":"...","relation":"...","restriction":"..."}]}.
No layout, action, answer or other fields.
"""


@dataclass(frozen=True)
class DeepSeekExploreRoute(DeepSeekRoute):
    """DeepSeek route frozen with the Explore prompt; the reply is one JSON object."""

    @property
    def frozen(self) -> Frozen:
        return Frozen(route=DEEPSEEK_EXPLORE_ROUTE, prompt=_EXPLORE_PROMPT, parameters={
            **self.options, "endpoint": f"https://{_FLASH_HOST}{_FLASH_PATH}",
            "retention": "external-provider",
        })

    def request(self, visible: str) -> Request:
        return self.frozen.request((
            Message(role="system", content=_EXPLORE_PROMPT), Message(role="user", content=visible),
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
LIVE_INPUT_LIMIT = 131_072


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

    _single_use = True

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

    def _approval_for(self, request: Request) -> Approval:
        """The approval that covers this request; one request for a single-use service."""
        return self._approval

    def _matches(self, route: LocalRoute | DeepSeekRoute, request: Request, shown: str) -> bool:
        """Whether the request is exactly what the route builds for this visible input."""
        return request == route.request(shown)

    def _wrong_task(self, visible: object) -> bool:
        """Whether the decoded visible input is not one of this task's."""
        return (not self._task or not isinstance(visible, dict)
                or visible.get("mode") != "wide" or visible.get("task_id") != self._task)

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
        route, approval = self.route, self._approval_for(request)
        provider = "DeepSeek" if isinstance(route, DeepSeekRoute) else "local"
        lmstudio = isinstance(route, LocalRoute) and route.protocol == "lmstudio"
        shown = request.messages[-1].content
        if ((isinstance(route, LocalRoute) and not lmstudio and not request.grammar)
                or request.digest != approval.request_digest or not self._matches(route, request, shown)
                or approval.manifest != approval.user or approval.manifest != approval.s0
                or not re.fullmatch("[0-9a-f]{64}", approval.manifest)):
            raise ValueError(f"unapproved {provider} request")
        external = isinstance(route, DeepSeekRoute)
        request.check_wide_secrets((self._secret,) if self._secret else (), external=external)
        visible = json.loads(shown, object_pairs_hook=unique_fields) if lmstudio else json.loads(shown)
        if self._wrong_task(visible):
            raise ValueError(f"wrong {provider} task")
        with self._guard:
            if self._used and self._single_use:
                raise ValueError("already consumed")
            self._used = True
        if lmstudio:
            path = LMSTUDIO_PATH
            body = lmstudio_body(request.messages[0].content, shown, route.max_tokens)
        else:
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
                if lmstudio:
                    conn.auto_open = 0  # Never reconnect implicitly while writing an approved POST.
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
                        if lmstudio:
                            read_lmstudio(response, self._capture_lmstudio)
                        raise ValueError(f"{provider} service rejected request")
                    expected = response.length
                    raw = (read_lmstudio(response, self._capture_lmstudio)
                           if lmstudio else response.read(262145))
                    # Bounded HTTPResponse.read may silently return a short prefix at EOF.
                    if isinstance(expected, int) and len(raw) < min(expected, 262145):
                        if lmstudio:
                            self.usage = lmstudio_usage(raw)
                        raise ConnectionError(f"incomplete {provider} response")
                    stage = "protocol"
                    if len(raw) > 262144:
                        if lmstudio:
                            self.usage = lmstudio_usage(raw)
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

    def _capture_lmstudio(self, raw: bytes) -> None:
        self.usage = lmstudio_usage(raw)

    def _parse(self, raw: bytes) -> Answer | None:
        if isinstance(self.route, LocalRoute) and self.route.protocol == "lmstudio":
            try:
                answer = parse_lmstudio(raw, self.route.max_tokens, actor=True)
            except RejectedAnswer as failure:
                self.usage = dict(failure.usage)
                if isinstance(failure, _LMStudioUsageError):
                    return None
                raise
            self.usage = dict(answer.usage)
            self.received = answer.raw
            return answer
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
        if route.protocol == "lmstudio" and secret != "":
            raise ValueError("LM Studio does not accept credentials")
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


class DeepSeekLiveService(_ChatService):
    """Multi-turn DeepSeek repair session under one standing signed grant.

    The transport rules of DeepSeekService still hold: one send per request,
    no retry, an absolute deadline, secret redaction and a bounded answer with
    cached-usage accounting. The difference is that a repair Session keeps its
    history, so a request may carry earlier turns and each request is bound to
    its own digest at launch from the grant.
    """

    _single_use = False

    def start_until(self, request: Request, deadline: float | None) -> Callable[[], Answer]:
        if deadline is None or not math.isfinite(deadline):
            raise ValueError("missing external deadline")
        return self._launch(request, time.monotonic(), deadline)

    def cancel_pending(self) -> None:
        """A finished live turn is not a batch launch: a refused answer keeps the next turn open."""
        return

    def __init__(self, route: DeepSeekRepairRoute, grant: DeepSeekGrant, *, secret: str,
                 gate: DispatchGate | None = None, input_limit: int = LIVE_INPUT_LIMIT) -> None:
        if type(route) is not DeepSeekRepairRoute or type(grant) is not DeepSeekGrant:
            raise ValueError("external repair route and grant required")
        if (not isinstance(grant.manifest, str) or not re.fullmatch("[0-9a-f]{64}", grant.manifest)
                or grant.manifest != grant.user or grant.manifest != grant.s0):
            raise ValueError("invalid DeepSeek grant")
        if not isinstance(secret, str) or not re.fullmatch(r"[!-~]+", secret):
            raise ValueError("invalid external credential")
        if type(input_limit) is not int or not 0 < input_limit <= LIVE_INPUT_LIMIT:
            raise ValueError("invalid input ceiling")
        super().__init__(route, DeepSeekApproval(grant.manifest, grant.user, grant.s0, ""),
                         secret=secret)
        self._grant = grant
        self._input_limit = input_limit
        if gate is not None:
            self._gate = gate

    @property
    def approval(self) -> Approval:
        raise ValueError("a live service approves each request by its digest")

    def _approval_for(self, request: Request) -> Approval:
        grant = self._grant
        return DeepSeekApproval(grant.manifest, grant.user, grant.s0, request.digest)

    def _matches(self, route: LocalRoute | DeepSeekRoute, request: Request, shown: str) -> bool:
        return request == route.frozen.request(request.messages, request.phase)

    def _wrong_task(self, visible: object) -> bool:
        return (not self._task or not isinstance(visible, dict)
                or not isinstance(visible.get("task"), dict)
                or not isinstance(visible.get("now"), dict))


class DeepSeekExploreService(_ChatService):
    """One approved DeepSeek Explore request under a standing signed grant.

    The visible input is W07's Explore JSON (``mode=wide, purpose=explore``);
    the request must equal the sole single-turn request of the frozen route.
    The transport rules match DeepSeekService: one send, no retry, deadline,
    redaction and cached-usage accounting.
    """

    def start_until(self, request: Request, deadline: float | None) -> Callable[[], Answer]:
        if deadline is None or not math.isfinite(deadline):
            raise ValueError("missing external deadline")
        return self._launch(request, time.monotonic(), deadline)

    def cancel_pending(self) -> None:
        self._gate.fail()

    def __init__(self, route: DeepSeekExploreRoute, grant: DeepSeekGrant, *, secret: str,
                 gate: DispatchGate | None = None, input_limit: int = FLASH_INPUT_LIMIT) -> None:
        if type(route) is not DeepSeekExploreRoute or type(grant) is not DeepSeekGrant:
            raise ValueError("external explore route and grant required")
        if (not isinstance(grant.manifest, str) or not re.fullmatch("[0-9a-f]{64}", grant.manifest)
                or grant.manifest != grant.user or grant.manifest != grant.s0):
            raise ValueError("invalid DeepSeek grant")
        if not isinstance(secret, str) or not re.fullmatch(r"[!-~]+", secret):
            raise ValueError("invalid external credential")
        if type(input_limit) is not int or not 0 < input_limit <= FLASH_INPUT_LIMIT:
            raise ValueError("invalid input ceiling")
        super().__init__(route, DeepSeekApproval(grant.manifest, grant.user, grant.s0, ""),
                         secret=secret)
        self._grant = grant
        self._input_limit = input_limit
        if gate is not None:
            self._gate = gate

    @property
    def approval(self) -> Approval:
        raise ValueError("an explore service approves its one request by digest")

    def _approval_for(self, request: Request) -> Approval:
        grant = self._grant
        return DeepSeekApproval(grant.manifest, grant.user, grant.s0, request.digest)

    def _wrong_task(self, visible: object) -> bool:
        return (not isinstance(visible, dict) or visible.get("mode") != "wide"
                or visible.get("purpose") != "explore")
