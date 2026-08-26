"""Retry, audit, checkpoint, and budget controls for formal experiments."""

from __future__ import annotations

import hashlib
import json
import math
import random
import socket
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 520})
PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 405, 408, 409, 422})


def _json_default(value: Any) -> str:
    return repr(value)


def request_hash(request: Any) -> str:
    payload = json.dumps(request, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _status_code(error: BaseException) -> int | None:
    for name in ("status_code", "status", "http_status"):
        value = getattr(error, name, None)
        if isinstance(value, int):
            return value
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _headers(error: BaseException) -> Mapping[str, Any]:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None) or {}
    return headers if isinstance(headers, Mapping) else {}


def _request_id(error: BaseException) -> str | None:
    headers = {str(key).lower(): value for key, value in _headers(error).items()}
    for key in ("x-request-id", "request-id", "cf-ray", "ray-id"):
        value = headers.get(key)
        if value:
            return str(value)[:128]
    for name in ("request_id", "requestId", "_request_id"):
        value = getattr(error, name, None)
        if value:
            return str(value)[:128]
    return None


def _error_kind(error: BaseException, status_code: int | None) -> str:
    name = type(error).__name__.lower()
    message = str(error).lower()
    if status_code == 429:
        return "rate_limit"
    if status_code in TRANSIENT_STATUS_CODES:
        return "transient_http"
    if any(token in name or token in message for token in ("timeout", "timed out", "deadline")):
        return "timeout"
    if isinstance(error, (TimeoutError, socket.timeout, ConnectionError, OSError)):
        return "transport"
    if status_code in PERMANENT_STATUS_CODES:
        return "permanent_http"
    if any(token in name or token in message for token in ("auth", "permission", "validation", "invalid", "notfound")):
        return "permanent"
    return "unknown"


@dataclass(frozen=True)
class ErrorClassification:
    retryable: bool
    kind: str
    status_code: int | None = None
    request_id: str | None = None
    response_summary: str | None = None


def classify_error(error: BaseException) -> ErrorClassification:
    status_code = _status_code(error)
    kind = _error_kind(error, status_code)
    retryable = kind in {"rate_limit", "transient_http", "timeout", "transport"}
    summary = " ".join(str(error).split())[:240] or type(error).__name__
    return ErrorClassification(retryable, kind, status_code, _request_id(error), summary)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    jitter_ratio: float = 0.2

    def delay(self, retry_number: int, random_value: float | None = None) -> float:
        raw = min(self.max_delay_seconds, self.base_delay_seconds * (2**retry_number))
        jitter = random.uniform(-self.jitter_ratio, self.jitter_ratio) if random_value is None else random_value
        return max(0.0, raw * (1.0 + jitter))


@dataclass
class AttemptAudit:
    attempt_id: str
    sample_id: str | None
    request_hash: str
    attempt_number: int
    started_at: float
    elapsed_seconds: float
    outcome: str
    error_type: str | None = None
    error_kind: str | None = None
    status_code: int | None = None
    response_summary: str | None = None
    request_id: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


class ReliableCallExecutor:
    """Owns the only retry loop around a provider call."""

    def __init__(
        self,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        audit_sink: Callable[[dict[str, Any]], None] | None = None,
        id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self.policy = policy or RetryPolicy()
        self.sleep = sleep
        self.audit_sink = audit_sink
        self.id_factory = id_factory

    def call(
        self,
        request: Any,
        function: Callable[[], Any],
        sample_id: str | None = None,
    ) -> tuple[Any, list[AttemptAudit]]:
        hashed = request_hash(request)
        audits: list[AttemptAudit] = []
        for attempt_number in range(self.policy.max_retries + 1):
            started = time.monotonic()
            attempt_id = self.id_factory()
            try:
                response = function()
                usage = _usage(response)
                audit = AttemptAudit(attempt_id, sample_id, hashed, attempt_number + 1, time.time(), time.monotonic() - started, "success", usage=usage)
                audits.append(audit)
                self._emit(audit)
                return response, audits
            except Exception as error:
                classification = classify_error(error)
                audit = AttemptAudit(
                    attempt_id,
                    sample_id,
                    hashed,
                    attempt_number + 1,
                    time.time(),
                    time.monotonic() - started,
                    "retryable_failure" if classification.retryable else "permanent_failure",
                    type(error).__name__,
                    classification.kind,
                    classification.status_code,
                    classification.response_summary,
                    classification.request_id,
                )
                audits.append(audit)
                self._emit(audit)
                if not classification.retryable or attempt_number >= self.policy.max_retries:
                    raise
                self.sleep(self.policy.delay(attempt_number))
        raise AssertionError("unreachable")

    def _emit(self, audit: AttemptAudit) -> None:
        if self.audit_sink is not None:
            self.audit_sink(asdict(audit))


def _usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, Mapping):
        usage = response.get("usage")
    if not usage:
        return {}
    result: dict[str, int] = {}
    for source, target in (("input_tokens", "input_tokens"), ("prompt_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("completion_tokens", "output_tokens")):
        value = usage.get(source) if isinstance(usage, Mapping) else getattr(usage, source, None)
        if isinstance(value, (int, float)):
            result[target] = result.get(target, 0) + int(value)
    return result


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class BudgetPolicy:
    successful_calls: int = 139
    max_attempts: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None

    def __post_init__(self) -> None:
        if self.successful_calls < 0:
            raise ValueError("successful_calls must be non-negative")
        if self.max_attempts is None:
            object.__setattr__(self, "max_attempts", math.ceil(self.successful_calls * 1.2))


class CheckpointStore:
    """Atomic JSON checkpoint keyed by sample id."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "samples": {}}
        with self.path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or not isinstance(data.get("samples", {}), dict):
            raise TypeError("invalid checkpoint")
        return data

    def get(self, sample_id: str) -> dict[str, Any] | None:
        record = self.data["samples"].get(sample_id)
        return dict(record) if isinstance(record, dict) else None

    def completed(self, sample_id: str) -> bool:
        record = self.get(sample_id)
        return bool(record and record.get("status") == "completed")

    def save(self, sample_id: str, record: Mapping[str, Any]) -> None:
        self.data["samples"][sample_id] = dict(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.data, handle, sort_keys=True, indent=2, default=_json_default)
            handle.flush()
        temporary.replace(self.path)


class ExperimentRunner:
    def __init__(self, checkpoint: CheckpointStore, executor: ReliableCallExecutor, budget: BudgetPolicy | None = None, result_path: str | Path | None = None) -> None:
        self.checkpoint = checkpoint
        self.executor = executor
        self.budget = budget or BudgetPolicy()
        self.attempts = 0
        self.successful_calls = sum(1 for record in checkpoint.data["samples"].values() if record.get("status") == "completed")
        self.result_path = Path(result_path) if result_path else None

    def run(self, samples: Iterable[Any], sample_id: Callable[[Any], str], request: Callable[[Any], Any], execute: Callable[[Any], Any]) -> list[dict[str, Any]]:
        results = []
        for sample in samples:
            identifier = sample_id(sample)
            existing = self.checkpoint.get(identifier)
            if existing and existing.get("status") == "completed":
                results.append(existing)
                continue
            if self.successful_calls >= self.budget.successful_calls:
                raise BudgetExceeded("successful call budget exhausted")
            audits: list[AttemptAudit] = []
            try:
                response, audits = self.executor.call(
                    request(sample), lambda sample=sample: execute(sample), identifier
                )
                self.attempts += len(audits)
                if self.attempts > (self.budget.max_attempts or 0):
                    raise BudgetExceeded("attempt budget exhausted")
                record = {"status": "completed", "sample_id": identifier, "request_hash": audits[-1].request_hash, "result": response, "usage": _usage(response), "attempts": [asdict(item) for item in audits]}
                self.successful_calls += 1
                self.checkpoint.save(identifier, record)
                self._append_result(record)
                results.append(record)
            except Exception:
                self.attempts += len(audits)
                self.checkpoint.save(identifier, {"status": "failed", "sample_id": identifier, "attempts": [asdict(item) for item in audits]})
                raise
        return results

    def _append_result(self, record: dict[str, Any]) -> None:
        if self.result_path is None:
            return
        self.result_path.parent.mkdir(parents=True, exist_ok=True)
        existing_ids = set()
        if self.result_path.exists():
            for line in self.result_path.read_text(encoding="utf-8").splitlines():
                if line:
                    existing_ids.add(json.loads(line).get("sample_id"))
        if record["sample_id"] not in existing_ids:
            with self.result_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")


@dataclass(frozen=True)
class CanaryConfig:
    model: str
    prompt: str
    max_tokens: int = 640
    consecutive_requests: int = 3


def run_canary(config: CanaryConfig, call: Callable[[str, str, int], Any]) -> dict[str, Any]:
    if config.max_tokens != 640:
        raise ValueError("canary must use max_tokens=640")
    if not config.model or not config.prompt:
        raise ValueError("canary requires model and prompt")
    responses = []
    for _ in range(config.consecutive_requests):
        responses.append(call(config.model, config.prompt, config.max_tokens))
    return {"passed": True, "model": config.model, "prompt_chars": len(config.prompt), "max_tokens": 640, "consecutive_requests": len(responses), "usage": [_usage(response) for response in responses]}
