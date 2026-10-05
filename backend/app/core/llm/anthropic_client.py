"""Anthropic adapter. The only file in the repo that imports ``anthropic``."""

from __future__ import annotations

import time
import uuid
from typing import Any

from app.core.llm.base import (
    BaseLLMClient,
    Caps,
    Completion,
    Enforcement,
    LLMUnavailableError,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)


class AnthropicClient(BaseLLMClient):
    """Strongest structured-output enforcement of the four providers.

    Two deliberate omissions, both because current Claude models reject them:
    ``temperature`` (and the rest of the sampling parameters) returns 400, and
    ``thinking`` is left unset so the model runs its default adaptive mode.
    Spend is controlled with ``effort`` instead.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        effort: str | None = None,
        max_repair_retries: int = 1,
    ) -> None:
        super().__init__(model, max_repair_retries)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError("anthropic SDK not installed") from exc
        # A bare client also resolves ANTHROPIC_AUTH_TOKEN or an `ant auth
        # login` profile, so an unset api_key is not proof of no credentials.
        self._client = (
            anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout)
            if api_key
            else anthropic.AsyncAnthropic(timeout=timeout)
        )
        self._effort = effort
        self.caps = Caps(
            provider="anthropic",
            structured_output=Enforcement.NATIVE_STRICT,
            tool_calling=True,
            supports_seed=False,
        )

    async def _complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None,  # noqa: ARG002 - rejected by current models
        tools: list[ToolSpec] | None,
        response_schema: dict[str, Any] | None,
        seed: int | None,  # noqa: ARG002 - unsupported
    ) -> Completion:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if system:
            kwargs["system"] = system

        output_config: dict[str, Any] = {}
        if self._effort:
            output_config["effort"] = self._effort
        if response_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": response_schema}
        if output_config:
            kwargs["output_config"] = output_config

        if tools:
            # strict=True makes the API itself reject off-schema arguments --
            # a second enforcement point in front of tools/validators.py (D4).
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                    "strict": True,
                }
                for t in tools
            ]

        started = time.perf_counter()
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            raise LLMUnavailableError(f"anthropic {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailableError(f"anthropic unreachable: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                # Never string-match serialized tool input; the SDK already
                # parsed it into a dict.
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
                )

        return Completion(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cached_input_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            ),
            provider="anthropic",
            model=self.model,
            enforcement=self.caps.structured_output,
            latency_ms=latency_ms,
            finish_reason=response.stop_reason,
        )

    async def aclose(self) -> None:
        await self._client.close()


def _uuid() -> str:  # pragma: no cover - helper for adapters without call ids
    return uuid.uuid4().hex[:12]
