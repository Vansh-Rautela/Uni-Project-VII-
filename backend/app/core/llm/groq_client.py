"""Groq adapter. The only file in the repo that imports ``groq``.

Groq's API is OpenAI-shaped. Structured output is
:attr:`Enforcement.NATIVE_JSON`: valid JSON is guaranteed, schema *adherence*
is best-effort, so the repair loop in ``base.py`` still earns its keep here.
"""

from __future__ import annotations

import json
import time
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


class GroqClient(BaseLLMClient):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_repair_retries: int = 1,
    ) -> None:
        super().__init__(model, max_repair_retries)
        try:
            import groq
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError("groq SDK not installed") from exc
        if not api_key:
            raise LLMUnavailableError("GROQ_API_KEY is not set")
        self._client = groq.AsyncGroq(api_key=api_key, timeout=timeout)
        self.caps = Caps(
            provider="groq",
            structured_output=Enforcement.NATIVE_JSON,
            tool_calling=True,
            supports_seed=True,
        )

    async def _complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None,
        tools: list[ToolSpec] | None,
        response_schema: dict[str, Any] | None,
        seed: int | None,
    ) -> Completion:
        import groq

        payload: list[dict[str, str]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend({"role": m.role, "content": m.content} for m in messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload,
            "max_completion_tokens": max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if seed is not None:
            kwargs["seed"] = seed
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_contract",
                    "schema": response_schema,
                    "strict": True,
                },
            }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except groq.APIStatusError as exc:
            raise LLMUnavailableError(f"groq {exc.status_code}: {exc.message}") from exc
        except groq.APIConnectionError as exc:
            raise LLMUnavailableError(f"groq unreachable: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        choice = response.choices[0]
        tool_calls: list[ToolCall] = []
        for call in choice.message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))

        usage = response.usage
        return Completion(
            text=choice.message.content or "",
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
            provider="groq",
            model=self.model,
            enforcement=self.caps.structured_output,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
        )

    async def aclose(self) -> None:
        await self._client.close()
