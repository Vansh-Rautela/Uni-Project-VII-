"""Ollama adapter: local models, no API key, no network egress.

The default provider for development (``llm_default`` in config) because it
costs nothing and works offline. Structured output is
:attr:`Enforcement.NATIVE_JSON` -- Ollama constrains decoding to a supplied
JSON Schema, but a 7B model's *semantic* adherence to an agent contract is
noticeably weaker than a hosted frontier model's. That gap is the point of the
provider ablation, not something to hide.
"""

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


class OllamaClient(BaseLLMClient):
    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        max_repair_retries: int = 1,
    ) -> None:
        super().__init__(model, max_repair_retries)
        try:
            import ollama
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError("ollama SDK not installed") from exc
        self._client = ollama.AsyncClient(host=host, timeout=timeout)
        self._host = host
        self.caps = Caps(
            provider="ollama",
            structured_output=Enforcement.NATIVE_JSON,
            # Model-dependent in practice (qwen2.5 and llama3.x support it).
            # A model that cannot will surface an honest error rather than
            # silently returning prose.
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
        payload: list[dict[str, str]] = []
        if system:
            payload.append({"role": "system", "content": system})
        payload.extend({"role": m.role, "content": m.content} for m in messages)

        options: dict[str, Any] = {"num_predict": max_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload,
            "options": options,
        }
        if response_schema is not None:
            kwargs["format"] = response_schema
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

        started = time.perf_counter()
        try:
            response = await self._client.chat(**kwargs)
        except Exception as exc:  # ollama raises ResponseError / httpx errors
            raise LLMUnavailableError(f"ollama ({self._host}) failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        message = response.message
        tool_calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=uuid.uuid4().hex[:12],  # Ollama does not issue call ids
                    name=call.function.name,
                    arguments=dict(call.function.arguments or {}),
                )
            )

        return Completion(
            text=message.content or "",
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=response.prompt_eval_count or 0,
                output_tokens=response.eval_count or 0,
            ),
            provider="ollama",
            model=self.model,
            enforcement=self.caps.structured_output,
            latency_ms=latency_ms,
            finish_reason=response.done_reason,
        )
