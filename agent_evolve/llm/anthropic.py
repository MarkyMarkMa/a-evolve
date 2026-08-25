"""Anthropic Claude LLM provider."""

from __future__ import annotations

import inspect
from typing import Any

from .base import LLMMessage, LLMProvider, LLMResponse
from ._client_config import transport_timeout_seconds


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


class AnthropicProvider(LLMProvider):
    """LLM provider using the Anthropic API (Claude models)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        timeout_seconds: float | None = None,
    ):
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic  (or: pip install agent-evolve[anthropic])")

        self.model = model
        client_kwargs = {"max_retries": 0}
        timeout = transport_timeout_seconds(timeout_seconds)
        if timeout:
            client_kwargs["timeout"] = timeout
        if api_key:
            client_kwargs["api_key"] = api_key
        self.client = anthropic.Anthropic(**client_kwargs)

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

        response = self.client.messages.create(**params)
        content_parts = []
        for block in response.content:
            if isinstance(block, str):
                content_parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                content_parts.append(block["text"])
            elif hasattr(block, "text"):
                content_parts.append(block.text)
        return LLMResponse(
            content="\n".join(content_parts),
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

        response = self.client.messages.create(**params)
        text_parts = [b.text for b in response.content if hasattr(b, "text")]
        return LLMResponse(
            content="\n".join(text_parts),
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            raw=response,
        )
