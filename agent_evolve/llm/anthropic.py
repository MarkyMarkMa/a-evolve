"""Anthropic Claude LLM provider."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from .base import LLMMessage, LLMProvider, LLMResponse
from ._client_config import transport_timeout_seconds
from .timeout import TimeoutRecord, TransportTimeout


class AnthropicResponseParseError(ValueError):
    """Raised when an Anthropic response has no solver-visible text blocks."""


ResponseAuditHook = Callable[[dict[str, Any]], None]
TransportAuditHook = Callable[[dict[str, Any]], None]


def _accepts_keyword_argument(callable_obj: Any, argument: str) -> bool:
    """Return whether a callable's signature accepts a keyword argument.

    If a wrapper does not expose an inspectable signature, retain the existing
    behavior and let the SDK surface any argument error from the actual call.
    """
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return True

    return argument in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _block_type(block: Any) -> str:
    block_type = getattr(block, "type", None)
    if isinstance(block_type, str) and block_type:
        return block_type
    return type(block).__name__


def _usage_metadata(usage: Any) -> dict[str, Any]:
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped

    dict_method = getattr(usage, "dict", None)
    if callable(dict_method):
        dumped = dict_method(exclude_none=True)
        if isinstance(dumped, dict):
            return dumped

    metadata = {}
    for field in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        value = getattr(usage, field, None)
        if value is not None:
            metadata[field] = value
    return metadata


def _response_audit_metadata(response: Any) -> dict[str, Any]:
    content = getattr(response, "content", None) or []
    return {
        "model": getattr(response, "model", None),
        "usage": _usage_metadata(getattr(response, "usage", None)),
        "stop_reason": getattr(response, "stop_reason", None),
        "block_types": [_block_type(block) for block in content],
    }


def _extract_text(response: Any) -> str:
    text_parts = [block.text for block in response.content if _block_type(block) == "text"]
    if not text_parts:
        block_types = [_block_type(block) for block in response.content]
        raise AnthropicResponseParseError(
            "Anthropic response contained no text blocks "
            f"(block_types={block_types!r}, stop_reason={response.stop_reason!r})"
        )
    return "\n".join(text_parts)


class AnthropicProvider(LLMProvider):
    """LLM provider using the Anthropic API (Claude models)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        response_audit_hook: ResponseAuditHook | None = None,
        transport_audit_hook: TransportAuditHook | None = None,
    ):
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic  (or: pip install agent-evolve[anthropic])")

        self.model = model
        self.timeout_seconds = transport_timeout_seconds(timeout_seconds)
        client_kwargs = {"max_retries": 0}
        if self.timeout_seconds:
            client_kwargs["timeout"] = self.timeout_seconds
        if api_key:
            client_kwargs["api_key"] = api_key
        self.client = anthropic.Anthropic(**client_kwargs)
        self.response_audit_hook = response_audit_hook
        self.last_response_audit: dict[str, Any] | None = None
        self.transport_audit_hook = transport_audit_hook
        self.last_transport_audit: dict[str, Any] | None = None

    def _audit_response(self, response: Any) -> None:
        metadata = _response_audit_metadata(response)
        self.last_response_audit = metadata
        response_audit_hook = getattr(self, "response_audit_hook", None)
        if response_audit_hook is not None:
            response_audit_hook(metadata)

    def _audit_transport(self, record: TimeoutRecord) -> None:
        metadata = asdict(record)
        self.last_transport_audit = metadata
        transport_audit_hook = getattr(self, "transport_audit_hook", None)
        if transport_audit_hook is not None:
            transport_audit_hook(metadata)

    def _request(self, params: dict[str, Any], kwargs: dict[str, Any]) -> Any:
        timeout = transport_timeout_seconds(
            kwargs.pop("timeout_seconds", getattr(self, "timeout_seconds", 0.0))
        )
        phase = str(kwargs.pop("request_phase", "completion"))
        if timeout:
            params["timeout"] = timeout

        started = time.monotonic()
        try:
            response = self.client.messages.create(**params)
        except Exception as exc:
            timeout_names = {
                "APITimeoutError",
                "ConnectTimeout",
                "ReadTimeout",
                "TimeoutException",
            }
            if not isinstance(exc, TimeoutError) and type(exc).__name__ not in timeout_names:
                raise
            record = TimeoutRecord(
                phase=phase,
                limit_seconds=timeout,
                elapsed_seconds=time.monotonic() - started,
                timed_out=True,
                response_received=False,
                network_retry=False,
                usage={},
            )
            self._audit_transport(record)
            raise TransportTimeout(record) from exc

        record = TimeoutRecord(
            phase=phase,
            limit_seconds=timeout,
            elapsed_seconds=time.monotonic() - started,
            timed_out=False,
            response_received=True,
            network_retry=False,
            usage=_usage_metadata(getattr(response, "usage", None)),
        )
        self._audit_transport(record)
        return response

    def complete(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        **kwargs,
    ) -> LLMResponse:
        system = None
        api_messages = []
        for m in messages:
            if m.role == "system":
                system = m.content
            else:
                api_messages.append({"role": m.role, "content": m.content})

        params: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": max_tokens,
        }
        if _accepts_keyword_argument(self.client.messages.create, "temperature"):
            params["temperature"] = temperature
        if system:
            params["system"] = system

        response = self._request(params, kwargs)
        self._audit_response(response)
        return LLMResponse(
            content=_extract_text(response),
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            raw=response,
        )

    def complete_with_tools(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
        **kwargs,
    ) -> LLMResponse:
        system = None
        api_messages = []
        for m in messages:
            if m.role == "system":
                system = m.content
            else:
                api_messages.append({"role": m.role, "content": m.content})

        params: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": max_tokens,
            "tools": tools,
        }
        if system:
            params["system"] = system

        response = self._request(params, kwargs)
        self._audit_response(response)
        return LLMResponse(
            content=_extract_text(response),
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            raw=response,
        )
