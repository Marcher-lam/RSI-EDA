"""One local, unprivileged interpreter. No host workspace, network or model service."""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import threading
from contextvars import ContextVar
from copy import deepcopy
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, IO

if TYPE_CHECKING:
    from rsi_eda.actor.interpreter import Answered, Channel, Exchange, Limits, ProgramResult

# The only runtime used from the local image is isolated CPython 3.12.
IMAGE = "sha256:90032ce088708889b60c00d491897916f4deb882facda27db59fd10fb68729ef"
_FRAME = 256 * 1024
_MEMORY = 96 * 1024**2
_CPU = 2


@dataclass(frozen=True)
class Isolation:
    worker_id: str
    uid: int
    capabilities: int
    cpu_seconds: int
    memory_bytes: int
    scratch: str
    readonly: bool
    no_network: bool
    reaped: bool = False
    elapsed: float = 0
    image: str = IMAGE


@dataclass(frozen=True)
class Execution:
    program: ProgramResult
    isolation: Isolation | None


def _pack(value: object) -> object:
    # JSON objects would coerce integer keys to str and silently erase tuples.
    if isinstance(value, dict):
        return ["map", [[_pack(k), _pack(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_pack(v) for v in value]]
    return value


def _unpack(value: object) -> Any:
    if not isinstance(value, list):
        return value
    tag, items = value
    if tag == "map":
        return {_unpack(k): _unpack(v) for k, v in items}
    if tag not in ("tuple", "list"):
        raise ValueError("unknown frame type")
    return (tuple if tag == "tuple" else list)(_unpack(v) for v in items)


def _send(pipe: IO[bytes], data: object) -> None:
    body = json.dumps(_pack(data), allow_nan=False).encode() + b"\n"
    if len(body) > _FRAME:
        raise ValueError("worker frame too long")
    pipe.write(body)
    pipe.flush()


def _receive(pipe: IO[bytes]) -> dict[str, Any]:
    line = pipe.readline(_FRAME)
    if not line.endswith(b"\n"):
        raise EOFError("incomplete worker frame")
    data = _unpack(json.loads(line))
    if not isinstance(data, dict):
        raise ValueError("invalid worker frame")
    return data


class _Tools:
    def call(self, name: str, arguments: tuple[object, ...],
             keywords: Mapping[str, object]) -> Answered:
        from rsi_eda.actor.interpreter import Answered

        _send(sys.stdout.buffer, dict(tool=name, arguments=arguments, keywords=keywords))
        return Answered(**_receive(sys.stdin.buffer))


def _guest() -> None:
    import resource
    from rsi_eda.actor.interpreter import Limits, execute

    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY, _MEMORY))
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    memory = int(Path("/sys/fs/cgroup/memory.max").read_text())
    if (memory != _MEMORY or resource.getrlimit(resource.RLIMIT_AS) != (_MEMORY, _MEMORY)
            or resource.getrlimit(resource.RLIMIT_CPU) != (_CPU, _CPU)
            or int(status["NoNewPrivs"]) != 1 or os.listdir("/scratch")):
        raise RuntimeError("worker limits unavailable")
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    signal.signal(signal.SIGXCPU, lambda *_: os._exit(152))
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU - 1, _CPU))
    _send(sys.stdout.buffer, dict(uid=os.getuid(), capabilities=int(status["CapEff"], 16),
          cpu_seconds=_CPU, memory_bytes=memory, scratch=os.getcwd(),
          readonly=bool(os.statvfs("/").f_flag & os.ST_RDONLY),
          no_network=len(Path("/proc/net/route").read_text().splitlines()) == 1))
    job = _receive(sys.stdin.buffer)
    limits = Limits(**job["limits"])
    signal.setitimer(signal.ITIMER_REAL, limits.seconds)
    ran = execute(job["source"], limits, _Tools())
    last = ran.exchanges[-1].reply if ran.exchanges else None
    failed = asdict(last) if last and last.outcome == "failed" else None
    _send(sys.stdout.buffer, dict(failed=failed, outcome=ran.outcome, reason=ran.reason, steps=ran.steps,
          nodes=ran.nodes, calls=ran.calls, source_bytes=ran.source_bytes, seconds=ran.seconds))


def _docker() -> list[str]:
    socket = Path.home() / ".docker/run/docker.sock"
    if not socket.is_socket():
        socket = Path("/var/run/docker.sock")
    return ["docker", "-H", f"unix://{socket}"]


def worker_available() -> bool:
    """Report the local asset prerequisite without pulling or starting an image."""
    try:
        return subprocess.run([*_docker(), "image", "inspect", IMAGE], capture_output=True,
                              timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _command(worker: str, folder: Path) -> list[str]:
    return [*_docker(), "create", "-i", "--name", worker,
            "--pull=never", "--network=none", "--read-only", "--user=65534:65534",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=1",
            "--tmpfs=/scratch:rw,noexec,nosuid,nodev,size=1m,mode=0700,uid=65534,gid=65534",
            "--workdir=/scratch", "--cpus=1", f"--ulimit=cpu={_CPU}:{_CPU}",
            f"--memory={_MEMORY}", f"--memory-swap={_MEMORY}",
            "--mount", f"type=bind,src={folder},dst=/engine,readonly",
            "--entrypoint=/usr/local/bin/python3", IMAGE, "-IBS", "/engine/rsi_eda/actor/isolated_worker.py"]


_TOOLS = frozenset(("inspect", "rule", "measure", "preview", "edit", "undo",
                    "reset", "verify", "run_experience"))
_active: ContextVar[tuple[Channel, str, Isolation, float, threading.Event] | None] = ContextVar("active", default=None)


def active_worker(channel: Channel, source: str) -> str | None:
    """Only the exact channel called by the supervisor holds a live grant."""
    live = _active.get()
    if live and live[0] is channel and live[1] == source and time.monotonic() < live[3] and live[4].is_set():
        return live[2].worker_id
    return None


def _call(msg: dict[str, Any], channel: Channel, program: str, proof: Isolation, deadline: float) -> Exchange:
    from rsi_eda.actor.interpreter import Answered, Exchange

    name, args, kwargs = msg["tool"], msg["arguments"], msg["keywords"]
    if not (type(name) is str and type(args) is tuple and type(kwargs) is dict):
        raise ValueError("bad request")
    answers: queue.SimpleQueue[Answered] = queue.SimpleQueue()
    live = threading.Event()
    live.set()

    def invoke() -> None:
        token = _active.set((channel, program, proof, deadline, live))
        try:
            if not active_worker(channel, program):
                return
            response = channel.call(name, deepcopy(args), deepcopy(kwargs))
            answers.put(Answered(outcome=response.outcome, value=deepcopy(response.value),
                                 reason=response.reason))
        except (Exception, SystemExit) as exc:
            answers.put(Answered(outcome="failed", reason=f"channel raised {type(exc).__name__}"))
        finally:
            live.clear()
            _active.reset(token)

    reply = Answered(outcome="refused", reason="not an allowed tool")
    if name in _TOOLS:
        threading.Thread(target=invoke, daemon=True).start()
        try:
            reply = answers.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            live.clear()
            reply = Answered(outcome="failed", reason="tool wall limit")
    return Exchange(tool=name, arguments=tuple(args), keywords=kwargs, reply=reply)


def _supervise(worker: str, program: str, limits: Limits, channel: Channel) -> Execution:
    from rsi_eda.actor.interpreter import Answered, ProgramResult

    exchanges: list[Exchange] = []
    proof: Isolation | None = None
    start = time.monotonic()
    with subprocess.Popen([*_docker(), "start", "-ai", worker], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdin and proc.stdout
        guard = threading.Timer(10 + limits.seconds, proc.kill)
        guard.start()
        try:
            proof = Isolation(worker_id=worker, **_receive(proc.stdout))
            if proof != Isolation(worker, 65534, 0, _CPU, _MEMORY, "/scratch", True, True):
                raise ValueError("worker privileges")
            deadline = time.monotonic() + limits.seconds
            _send(proc.stdin, dict(source=program, limits=asdict(limits)))
            while "tool" in (msg := _receive(proc.stdout)):
                if len(exchanges) >= limits.calls:
                    raise ValueError("too many requests")
                exchange = _call(msg, channel, program, proof, deadline)
                exchanges.append(exchange)
                if time.monotonic() >= deadline:
                    raise TimeoutError("tool wall limit")
                try:
                    _send(proc.stdin, vars(exchange.reply))
                except (ValueError, TypeError, RecursionError):
                    failure = Answered(outcome="failed", reason="invalid or oversized tool response")
                    exchanges[-1] = replace(exchange, reply=failure)
                    _send(proc.stdin, vars(failure))
            if proc.wait(timeout=3) != 0:
                raise ValueError("worker failed")
            # A response may have exceeded the remaining interpreter value budget.
            if msg.get("calls") != len(exchanges):
                raise ValueError("guest call not delivered")
            if (failed := msg.pop("failed")) is not None:
                exchanges[-1] = replace(exchanges[-1], reply=Answered(**failed))
            ran = ProgramResult(exchanges=tuple(exchanges), **msg)
            if ran.reason.startswith("MemoryError:"):
                ran = replace(ran, outcome="EXHAUSTED", reason="memory limit")
            if ran.outcome == "EXHAUSTED" and ran.reason.endswith(" seconds"):
                ran = replace(ran, reason="wall limit")
        except TimeoutError:
            ran = ProgramResult(outcome="EXHAUSTED", reason="tool wall limit",
                source_bytes=len(program.encode()), nodes=0, steps=0, calls=len(exchanges),
                exchanges=tuple(exchanges), seconds=time.monotonic() - start)
        except EOFError:
            code = proc.wait(timeout=3)
            reason = {124: "wall limit", 152: "CPU limit"}.get(code)
            ran = ProgramResult(outcome="EXHAUSTED" if reason else "FAILED",
                reason=reason or f"worker stream ended ({code})",
                source_bytes=len(program.encode()), nodes=0, steps=0, calls=len(exchanges),
                exchanges=tuple(exchanges), seconds=time.monotonic() - start)
        except Exception as exc:
            ran = ProgramResult(outcome="FAILED", reason=f"worker IPC: {type(exc).__name__}",
                source_bytes=len(program.encode("utf8", "surrogatepass")), nodes=0, steps=0,
                calls=len(exchanges), exchanges=tuple(exchanges), seconds=time.monotonic() - start)
        finally:
            guard.cancel()
            if proc.poll() is None:
                proc.kill()
    return Execution(ran, proof)


def execute_isolated(program: str, limits: Limits, channel: Channel) -> Execution:
    """Never fall back to in-process execution. Remove the exact container before release."""
    from rsi_eda.actor.interpreter import ProgramResult

    started = time.monotonic()
    worker = "rsi-" + uuid.uuid4().hex
    result: Execution | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="rsi-") as temp:
            folder = Path(temp)
            folder.chmod(0o755)
            dest = folder / "rsi_eda/actor"
            dest.mkdir(parents=True)
            for name in ("interpreter.py", "isolated_worker.py"):
                shutil.copyfile(Path(__file__).with_name(name), dest / name)
                (dest / name).chmod(0o444)
            try:
                subprocess.run(_command(worker, folder), check=True, capture_output=True, timeout=10)
                result = _supervise(worker, program, limits, channel)
            finally:
                subprocess.run([*_docker(), "rm", "-fv", worker], check=True,
                               capture_output=True, timeout=5)
        if not result.isolation:
            return result
        return Execution(result.program, replace(result.isolation, reaped=True,
                                                 elapsed=time.monotonic() - started))
    except Exception as exc:
        if result:
            return Execution(replace(result.program, outcome="FAILED",
                             reason=f"worker cleanup: {type(exc).__name__}"), result.isolation)
        return Execution(ProgramResult(outcome="FAILED", reason=f"isolation: {type(exc).__name__}",
            source_bytes=len(program.encode("utf8", "surrogatepass")), nodes=0, steps=0, calls=0,
            exchanges=(), seconds=time.monotonic() - started), None)


if __name__ == "__main__":
    sys.path.insert(0, "/engine")
    _guest()
