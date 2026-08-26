from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_evolve.llm.anthropic import AnthropicProvider, AnthropicResponseParseError
from agent_evolve.llm.base import LLMMessage
from agent_evolve.llm.timeout import TransportTimeout


def _provider_for_response(response, audit_hook=None):
    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.model = "configured-model"
    provider.client = MagicMock()
    provider.client.messages.create.return_value = response
    provider.response_audit_hook = audit_hook
    provider.last_response_audit = None
    provider.timeout_seconds = 0
    provider.transport_audit_hook = None
    provider.last_transport_audit = None
    return provider


def _provider_for_messages(messages):
    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.model = "claude-test"
    provider.client = SimpleNamespace(messages=messages)
    provider.response_audit_hook = None
    provider.last_response_audit = None
    provider.timeout_seconds = 0
    provider.transport_audit_hook = None
    provider.last_transport_audit = None
    return provider


def _response(*blocks, model="resolved-model", stop_reason="end_turn"):
    return SimpleNamespace(
        content=list(blocks),
        model=model,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=11, output_tokens=7),
    )


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _thinking(thinking):
    return SimpleNamespace(type="thinking", thinking=thinking)


def test_client_disables_sdk_retries_and_configures_native_timeout(monkeypatch):
    import anthropic

    client_factory = MagicMock(return_value=SimpleNamespace(messages=MagicMock()))
    monkeypatch.setattr(anthropic, "Anthropic", client_factory)

    AnthropicProvider(
        model="configured-model",
        api_key="test-key",
        timeout_seconds=90,
    )

    client_factory.assert_called_once_with(
        max_retries=0,
        timeout=90,
        api_key="test-key",
    )


def test_complete_extracts_text_block_only():
    provider = _provider_for_response(_response(_text("answer")))

    result = provider.complete([LLMMessage(role="user", content="question")])

    assert result.content == "answer"
    assert result.usage == {"input_tokens": 11, "output_tokens": 7}


def test_complete_excludes_thinking_and_extracts_text():
    provider = _provider_for_response(
        _response(_thinking("private reasoning"), _text("final answer"))
    )

    result = provider.complete([LLMMessage(role="user", content="question")])

    assert result.content == "final answer"
    assert "private reasoning" not in result.content


def test_complete_merges_multiple_text_blocks_in_order():
    provider = _provider_for_response(
        _response(_text("first"), _thinking("hidden"), _text("second"))
    )

    result = provider.complete([LLMMessage(role="user", content="question")])

    assert result.content == "first\nsecond"


def test_complete_raises_classifiable_error_without_text_blocks():
    provider = _provider_for_response(
        _response(_thinking("private reasoning"), stop_reason="max_tokens")
    )

    with pytest.raises(AnthropicResponseParseError, match="no text blocks"):
        provider.complete([LLMMessage(role="user", content="question")])


def test_response_metadata_is_audited_before_parse_failure():
    audited = []
    provider = _provider_for_response(
        _response(_thinking("private reasoning"), model="resolved-model-2026", stop_reason="max_tokens"),
        audited.append,
    )

    with pytest.raises(AnthropicResponseParseError):
        provider.complete([LLMMessage(role="user", content="question")])

    assert audited == [
        {
            "model": "resolved-model-2026",
            "usage": {"input_tokens": 11, "output_tokens": 7},
            "stop_reason": "max_tokens",
            "block_types": ["thinking"],
        }
    ]
    assert provider.last_response_audit == audited[0]
    assert provider.last_transport_audit["response_received"] is True
    assert provider.last_transport_audit["usage"] == {
        "input_tokens": 11,
        "output_tokens": 7,
    }


def test_solver_request_uses_90_second_native_timeout_and_audits_usage():
    provider = _provider_for_response(_response(_text("answer")))
    transport_records = []
    provider.transport_audit_hook = transport_records.append

    provider.complete(
        [LLMMessage(role="user", content="question")],
        timeout_seconds=90,
        request_phase="solver",
    )

    assert provider.client.messages.create.call_args.kwargs["timeout"] == 90
    assert transport_records[0]["phase"] == "solver"
    assert transport_records[0]["limit_seconds"] == 90
    assert transport_records[0]["network_retry"] is False
    assert transport_records[0]["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_proposal_request_uses_180_second_native_timeout():
    provider = _provider_for_response(_response(_text("candidate")))

    provider.complete(
        [LLMMessage(role="user", content="propose")],
        timeout_seconds=180,
        request_phase="proposal",
    )

    assert provider.client.messages.create.call_args.kwargs["timeout"] == 180
    assert provider.last_transport_audit["phase"] == "proposal"
    assert provider.last_transport_audit["limit_seconds"] == 180


def test_native_timeout_is_classified_without_retry_or_usage():
    class APITimeoutError(Exception):
        pass

    provider = _provider_for_response(_response(_text("unused")))
    provider.client.messages.create.side_effect = APITimeoutError("read deadline")

    with pytest.raises(TransportTimeout) as caught:
        provider.complete(
            [LLMMessage(role="user", content="question")],
            timeout_seconds=90,
            request_phase="solver",
        )

    assert provider.client.messages.create.call_count == 1
    assert caught.value.record.timed_out is True
    assert caught.value.record.response_received is False
    assert caught.value.record.network_retry is False
    assert caught.value.record.usage == {}


def test_real_text_property_error_is_not_swallowed():
    class BrokenTextBlock:
        type = "text"

        @property
        def text(self):
            raise RuntimeError("broken SDK object")

    provider = _provider_for_response(_response(BrokenTextBlock()))

    with pytest.raises(RuntimeError, match="broken SDK object"):
        provider.complete([LLMMessage(role="user", content="question")])


def test_real_audit_hook_error_is_not_swallowed():
    def broken_audit_hook(metadata):
        raise RuntimeError("audit persistence failed")

    provider = _provider_for_response(_response(_text("answer")), broken_audit_hook)

    with pytest.raises(RuntimeError, match="audit persistence failed"):
        provider.complete([LLMMessage(role="user", content="question")])


class MessagesWithoutTemperature:
    def __init__(self):
        self.call = None

    def create(self, *, model, messages, max_tokens, system):
        self.call = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "system": system,
        }
        return _response(_text("FIXED"))


class MessagesWithTemperature:
    def __init__(self):
        self.temperature = None

    def create(self, *, model, messages, max_tokens, temperature):
        self.temperature = temperature
        return _response(_text("FIXED"))


class MessagesRaisingTypeError:
    def create(self, *, model, messages, max_tokens, temperature):
        raise TypeError("SDK request processing failed")


def test_complete_omits_temperature_when_sdk_does_not_accept_it():
    messages_api = MessagesWithoutTemperature()
    provider = _provider_for_messages(messages_api)

    result = provider.complete(
        [LLMMessage("system", "Be concise"), LLMMessage("user", "Reply FIXED")],
        max_tokens=16,
        temperature=0.2,
    )

    assert messages_api.call == {
        "model": "claude-test",
        "messages": [{"role": "user", "content": "Reply FIXED"}],
        "max_tokens": 16,
        "system": "Be concise",
    }
    assert result.content == "FIXED"
    assert result.usage == {"input_tokens": 11, "output_tokens": 7}


def test_complete_preserves_temperature_when_sdk_accepts_it():
    messages_api = MessagesWithTemperature()
    provider = _provider_for_messages(messages_api)

    provider.complete([LLMMessage("user", "Reply FIXED")], temperature=0.4)

    assert messages_api.temperature == 0.4


def test_complete_does_not_mask_type_error_from_sdk_call():
    provider = _provider_for_messages(MessagesRaisingTypeError())

    with pytest.raises(TypeError, match="SDK request processing failed"):
        provider.complete([LLMMessage("user", "Reply FIXED")])
