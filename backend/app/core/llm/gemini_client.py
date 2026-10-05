"""Gemini adapter. The only file in the repo that imports ``google.genai``."""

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


class GeminiClient(BaseLLMClient):
    """Constrained decoding via ``response_json_schema``.

    Gemini has no assistant/user/system triple: the system prompt goes in
    ``config.system_instruction`` and assistant turns are role ``model``.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,  # noqa: ARG002 - set per-request by the SDK
        max_repair_retries: int = 1,
    ) -> None:
        super().__init__(model, max_repair_retries)
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError("google-genai SDK not installed") from exc
        if not api_key:
            raise LLMUnavailableError("GEMINI_API_KEY is not set")
        self._client = genai.Client(api_key=api_key)
        self.caps = Caps(
            provider="gemini",
            structured_output=Enforcement.NATIVE_STRICT,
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
        from google.genai import errors as genai_errors
        from google.genai import types

        # Annotated broadly: the SDK's parameter type is a wide union and
        # list[Content] is not compatible with it under invariance.
        contents: list[Any] = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
        ]

        config_kwargs: dict[str, Any] = {"max_output_tokens": max_tokens}
        if system:
            config_kwargs["system_instruction"] = system
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if seed is not None:
            config_kwargs["seed"] = seed
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = response_schema
        if tools:
            config_kwargs["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.input_schema,
                        )
                        for t in tools
                    ]
                )
            ]

        started = time.perf_counter()
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            raise LLMUnavailableError(f"gemini error: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        candidates = response.candidates or []
        finish_reason = None
        if candidates:
            top = candidates[0]
            finish_reason = str(top.finish_reason) if top.finish_reason else None
            for part in (top.content.parts or []) if top.content else []:
                if part.text:
                    text_parts.append(part.text)
                if part.function_call:
                    tool_calls.append(
                        ToolCall(
                            id=part.function_call.id or uuid.uuid4().hex[:12],
                            name=part.function_call.name or "",
                            arguments=dict(part.function_call.args or {}),
                        )
                    )

        meta = response.usage_metadata
        return Completion(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0,
                output_tokens=(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0,
                cached_input_tokens=(
                    (getattr(meta, "cached_content_token_count", 0) or 0) if meta else 0
                ),
            ),
            provider="gemini",
            model=self.model,
            enforcement=self.caps.structured_output,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )
