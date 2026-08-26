from __future__ import annotations

import multiprocessing
from pathlib import Path
import time

import pytest

from agent_evolve.llm.anthropic import AnthropicProvider
from agent_evolve.llm.base import LLMMessage
from agent_evolve.llm.timeout import TransportTimeout, run_with_hard_timeout


def blocking_call(delay: float) -> dict:
    time.sleep(delay)
    return {"usage": {"input_tokens": 4, "output_tokens": 5}}


def successful_call() -> dict:
    return {"usage": {"input_tokens": 4, "output_tokens": 5}}


def large_successful_call() -> dict:
    return {"content": "x" * 5_000_000, "usage": {"input_tokens": 4, "output_tokens": 5}}


def incrementing_block(marker: str, delay: float) -> dict:
    marker_path = Path(marker)
    marker_path.write_text(marker_path.read_text() + "1" if marker_path.exists() else "1")
    time.sleep(delay)
    return {}


def test_90_second_gate_terminates_blocking_transport():
    started = time.monotonic()
    with pytest.raises(TransportTimeout) as caught:
        run_with_hard_timeout(
            blocking_call,
            5,
            timeout_seconds=0.1,
            phase="solver",
        )

    record = caught.value.record
    assert time.monotonic() - started < 2
    assert record.timed_out is True
    assert record.response_received is False
    assert record.network_retry is False
    assert record.usage == {}


def test_180_second_proposal_gate_is_recorded():
    _, record = run_with_hard_timeout(
        successful_call,
        timeout_seconds=180,
        phase="proposal",
    )

    assert record.phase == "proposal"
    assert record.limit_seconds == 180
    assert record.response_received is True
    assert record.network_retry is False
    assert record.usage == {"input_tokens": 4, "output_tokens": 5}


def test_large_returned_response_is_not_misclassified_as_timeout():
    response, record = run_with_hard_timeout(
        large_successful_call,
        timeout_seconds=2,
        phase="solver",
    )

    assert len(response["content"]) == 5_000_000
    assert record.timed_out is False
    assert record.response_received is True


def test_timeout_does_not_make_an_extra_call():
    marker = Path(".pytest_transport_timeout_counter")
    marker.unlink(missing_ok=True)

    with pytest.raises(TransportTimeout):
        run_with_hard_timeout(
            incrementing_block,
            str(marker),
            5,
            timeout_seconds=0.5,
            phase="solver",
        )

    assert marker.read_text() == "1"
    marker.unlink()


def test_child_process_is_cleaned_up_after_timeout():
    with pytest.raises(TransportTimeout):
        run_with_hard_timeout(
            blocking_call,
            5,
            timeout_seconds=0.1,
            phase="solver",
        )

    time.sleep(0.05)
    assert not any(child.is_alive() for child in multiprocessing.active_children())


def test_anthropic_text_and_thinking_blocks_are_compatible():
    class TextBlock:
        type = "text"
        text = "answer"

    class ThinkingBlock:
        type = "thinking"
        thinking = "private reasoning"

    class Usage:
        input_tokens = 3
        output_tokens = 2

    class Response:
        content = [ThinkingBlock(), TextBlock()]
        usage = Usage()

    class Messages:
        def create(self, **params):
            assert params["max_tokens"] == 10
            assert params["temperature"] == 0
            return Response()

    class Client:
        messages = Messages()

    provider = object.__new__(AnthropicProvider)
    provider.model = "test-model"
    provider.client = Client()

    response = provider.complete(
        [LLMMessage(role="user", content="question")],
        max_tokens=10,
    )

    assert response.content == "answer"
    assert response.usage == {"input_tokens": 3, "output_tokens": 2}
