from __future__ import annotations

from dataclasses import dataclass

import pytest

from agent_evolve.experiment.reliability import (
    BudgetExceeded,
    BudgetPolicy,
    CanaryConfig,
    CheckpointStore,
    ExperimentRunner,
    ReliableCallExecutor,
    RetryPolicy,
    classify_error,
    run_canary,
)


class HttpError(Exception):
    def __init__(self, status_code: int, message: str = "gateway failure") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = type("Response", (), {"headers": {"cf-ray": "abc123"}})()


@dataclass
class Response:
    content: str
    usage: dict[str, int]


@pytest.mark.parametrize("status_code", [520, 502, 503, 504, 429])
def test_transient_http_errors_retry_and_success(status_code: int) -> None:
    calls = 0
    sleeps: list[float] = []

    def function() -> Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HttpError(status_code)
        return Response("ok", {"input_tokens": 4, "output_tokens": 2})

    response, audits = ReliableCallExecutor(
        RetryPolicy(max_retries=2, base_delay_seconds=1, jitter_ratio=0), sleep=sleeps.append
    ).call({"model": "target", "max_tokens": 640}, function, "sample-1")

    assert response.content == "ok"
    assert calls == 2
    assert len(audits) == 2
    assert audits[0].status_code == status_code
    assert audits[0].request_id == "abc123"
    assert audits[0].error_kind in {"transient_http", "rate_limit"}
    assert audits[1].outcome == "success"
    assert sleeps == [1]


def test_continuous_520_stops_at_retry_budget() -> None:
    calls = 0

    def function() -> None:
        nonlocal calls
        calls += 1
        raise HttpError(520, "origin unavailable")

    with pytest.raises(HttpError):
        ReliableCallExecutor(RetryPolicy(max_retries=2), sleep=lambda _: None).call({}, function)
    assert calls == 3


def test_timeout_retries() -> None:
    calls = 0

    def function() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("read timed out")
        return "ok"

    result, audits = ReliableCallExecutor(RetryPolicy(max_retries=1), sleep=lambda _: None).call({}, function)
    assert result == "ok"
    assert audits[0].error_kind == "timeout"


@pytest.mark.parametrize("error", [HttpError(400, "invalid parameter"), HttpError(401, "unauthorized")])
def test_permanent_errors_do_not_retry(error: Exception) -> None:
    calls = 0

    def function() -> None:
        nonlocal calls
        calls += 1
        raise error

    classification = classify_error(error)
    assert classification.retryable is False
    with pytest.raises(type(error)):
        ReliableCallExecutor(RetryPolicy(max_retries=5), sleep=lambda _: None).call({}, function)
    assert calls == 1


def test_checkpoint_resume_deduplicates_results(tmp_path) -> None:
    checkpoint = CheckpointStore(tmp_path / "checkpoint.json")
    result_path = tmp_path / "results.jsonl"
    executor = ReliableCallExecutor(RetryPolicy(max_retries=0), sleep=lambda _: None)
    runner = ExperimentRunner(checkpoint, executor, BudgetPolicy(successful_calls=2), result_path)
    calls: list[str] = []

    def execute(sample: dict) -> dict:
        calls.append(sample["id"])
        return {"content": sample["id"], "usage": {"input_tokens": 3, "output_tokens": 1}}

    samples = [{"id": "baseline-19"}, {"id": "prompt-only-60"}]
    first = runner.run(samples, lambda sample: sample["id"], lambda sample: sample, execute)
    second = ExperimentRunner(
        CheckpointStore(tmp_path / "checkpoint.json"), executor, BudgetPolicy(successful_calls=2), result_path
    ).run(samples, lambda sample: sample["id"], lambda sample: sample, execute)

    assert [item["sample_id"] for item in first] == ["baseline-19", "prompt-only-60"]
    assert [item["sample_id"] for item in second] == [item["sample_id"] for item in first]
    assert [item["result"] for item in second] == [item["result"] for item in first]
    assert calls == ["baseline-19", "prompt-only-60"]
    assert len(result_path.read_text(encoding="utf-8").splitlines()) == 2


def test_failed_http_attempt_is_not_formal_result(tmp_path) -> None:
    checkpoint = CheckpointStore(tmp_path / "checkpoint.json")
    runner = ExperimentRunner(
        checkpoint,
        ReliableCallExecutor(RetryPolicy(max_retries=0), sleep=lambda _: None),
        BudgetPolicy(successful_calls=1),
    )
    with pytest.raises(HttpError):
        runner.run([{"id": "failed"}], lambda sample: sample["id"], lambda sample: sample, lambda _: (_ for _ in ()).throw(HttpError(520)))
    assert checkpoint.get("failed")["status"] == "failed"
    assert runner.successful_calls == 0


def test_usage_audit_and_canary() -> None:
    response = Response("ok", {"input_tokens": 10, "output_tokens": 5})
    result = run_canary(CanaryConfig("target-model", "x" * 100, consecutive_requests=3), lambda *_: response)
    assert result["passed"] is True
    assert result["max_tokens"] == 640
    assert result["usage"] == [{"input_tokens": 10, "output_tokens": 5}] * 3


def test_budget_defaults_to_twenty_percent_attempt_headroom() -> None:
    assert BudgetPolicy().max_attempts == 167
    with pytest.raises(ValueError):
        run_canary(CanaryConfig("model", "prompt", max_tokens=512), lambda *_: None)


def test_attempt_budget_does_not_expand_success_budget(tmp_path) -> None:
    runner = ExperimentRunner(
        CheckpointStore(tmp_path / "checkpoint.json"),
        ReliableCallExecutor(RetryPolicy(max_retries=1), sleep=lambda _: None),
        BudgetPolicy(successful_calls=1, max_attempts=1),
    )
    runner.run([{"id": "one"}], lambda sample: sample["id"], lambda sample: sample, lambda _: Response("ok", {}))
    with pytest.raises(BudgetExceeded):
        runner.run([{"id": "two"}], lambda sample: sample["id"], lambda sample: sample, lambda _: Response("ok", {}))
