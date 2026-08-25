"""Hard, process-level timeouts for synchronous provider calls."""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class TimeoutRecord:
    phase: str
    limit_seconds: float
    elapsed_seconds: float
    timed_out: bool
    response_received: bool
    network_retry: bool
    usage: dict[str, int]


class TransportTimeout(TimeoutError):
    """Raised after the child process has been terminated."""

    def __init__(self, record: TimeoutRecord):
        super().__init__(f"{record.phase} timed out after {record.limit_seconds:g}s")
        self.record = record


def _invoke(queue, function: Callable[..., Any], args: tuple, kwargs: dict) -> None:
    try:
        queue.put((True, function(*args, **kwargs)))
    except BaseException as exc:  # serialize the exception across the boundary
        queue.put((False, (type(exc).__name__, str(exc))))


def run_with_hard_timeout(
    function: Callable[..., Any],
    *args: Any,
    timeout_seconds: float,
    phase: str,
    **kwargs: Any,
) -> tuple[Any, TimeoutRecord]:
    """Run a synchronous call in a killable child process.

    The child is always joined or terminated before returning. A timeout is a
    transport timeout, never a retry: no response or usage is available and
    the record explicitly keeps ``network_retry`` false.
    """
    if timeout_seconds <= 0:
        value = function(*args, **kwargs)
        return value, TimeoutRecord(phase, timeout_seconds, 0.0, False, True, False, {})

    context = mp.get_context("spawn")
    queue = context.Queue(maxsize=1)
    process = context.Process(target=_invoke, args=(queue, function, args, kwargs))
    started = time.monotonic()
    process.start()
    process.join(timeout_seconds)
    elapsed = time.monotonic() - started

    if process.is_alive():
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
        record = TimeoutRecord(
            phase=phase,
            limit_seconds=timeout_seconds,
            elapsed_seconds=elapsed,
            timed_out=True,
            response_received=False,
            network_retry=False,
            usage={},
        )
        raise TransportTimeout(record)

    try:
        succeeded, payload = queue.get(timeout=1)
    except Exception as exc:
        record = TimeoutRecord(phase, timeout_seconds, elapsed, False, False, False, {})
        raise RuntimeError(f"{phase} exited without a result ({asdict(record)})") from exc
    if not succeeded:
        error_type, message = payload
        raise RuntimeError(f"{phase} failed in child: {error_type}: {message}")
    usage = getattr(payload, "usage", None)
    if usage is None and isinstance(payload, dict):
        usage = payload.get("usage", {})
    usage = usage or {}
    record = TimeoutRecord(phase, timeout_seconds, elapsed, False, True, False, dict(usage))
    return payload, record
