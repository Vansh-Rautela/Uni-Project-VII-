"""Provider-agnostic LLM interface.

Lifecycle role: the *only* place in the codebase that knows a model provider
exists (Section 3). Every agent, the NLP few-shot baseline, the memory
extractor and the grounding judge talk to this interface and nothing else.

Four providers are supported and they are **not** equally capable at the two
things D2 and D4 depend on -- typed agent contracts and tool proposals. Rather
than pretend uniformity, each adapter declares what it can enforce
(:class:`Enforcement`) and every call records what it actually got, so
contract adherence per provider is a measurable quantity rather than an
assumption. See eval/ablations (provider ablation).
"""

from __future__ import annotations

import abc
import json
from enum import StrEnum
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

Role = Literal["system", "user", "assistant"]


class Enforcement(StrEnum):
    """How strongly a provider can constrain output to a schema.

    Ordered weakest-last so ``max()`` picks the strongest available.
    """

    NATIVE_STRICT = "native_strict"
    """Provider constrains decoding to the schema (Anthropic output_config,
    Gemini response_schema). Invalid JSON is not representable."""

    NATIVE_JSON = "native_json"
    """Provider guarantees syntactically valid JSON against a supplied schema,
    but adherence is best-effort (Groq response_format, Ollama format)."""

    PROMPTED = "prompted"
    """No provider-side constraint. Schema goes in the prompt; we validate and
    repair. This is where contract violations actually happen."""


class LLMUnavailableError(RuntimeError):
    """Provider is not configured or not reachable. Health check reports it."""


class ContractViolationError(RuntimeError):
    """Model output failed schema validation after the repair budget ran out.

    Carries the offending payload so the trace can show what the agent
    actually produced -- an honest failure beats a silent default.
    """

    def __init__(self, message: str, *, raw: str, attempts: int) -> None:
        super().__init__(message)
        self.raw = raw
        self.attempts = attempts


class Message(BaseModel):
    role: Role
    content: str


class ToolSpec(BaseModel):
    """A tool as *offered* to the model. Not the executor's schema.

    The authoritative validation happens in tools/validators.py (D4); this is
    only what the model is shown.
    """

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    """A tool call the model *proposed*. Nothing has been executed yet (D4)."""

    id: str
    name: str
    arguments: dict[str, Any]


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Caps(BaseModel):
    """What one provider+model can actually do."""

    provider: str
    structured_output: Enforcement
    tool_calling: bool
    supports_system_prompt: bool = True
    supports_seed: bool = False
    max_context_tokens: int | None = None


class Completion(BaseModel):
    """One model response, plus everything the trace needs (Section 4.3)."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    provider: str
    model: str
    enforcement: Enforcement
    repair_attempts: int = 0
    latency_ms: float = 0.0
    finish_reason: str | None = None


class StructuredResult[ModelT: BaseModel](BaseModel):
    """A validated agent contract plus the call that produced it."""

    value: ModelT
    completion: Completion


def json_schema_for(schema: type[BaseModel]) -> dict[str, Any]:
    """Pydantic model -> a JSON Schema every provider accepts.

    Providers reject ``$ref``/``$defs`` and unspecified ``additionalProperties``
    to varying degrees, so inline the refs once here instead of per adapter.
    """
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"].startswith("#/$defs/"):
                target = defs.get(node["$ref"].split("/")[-1], {})
                merged = {**inline(target), **{k: v for k, v in node.items() if k != "$ref"}}
                return merged
            out = {k: inline(v) for k, v in node.items()}
            if out.get("type") == "object" and "additionalProperties" not in out:
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [inline(v) for v in node]
        return node

    result: dict[str, Any] = inline(raw)
    return result


def extract_json_object(text: str) -> str:
    """Pull the first balanced JSON object out of a chatty response.

    Needed only for :attr:`Enforcement.PROMPTED` providers, which tend to wrap
    JSON in prose or a fenced code block.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```")[1] if "```" in stripped[3:] else stripped[3:]
        stripped = stripped.removeprefix("json").strip()
    start = stripped.find("{")
    if start == -1:
        return stripped
    depth, in_string, escaped = 0, False, False
    for i, ch in enumerate(stripped[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : i + 1]
    return stripped[start:]


SCHEMA_INSTRUCTION = (
    "Reply with a single JSON object and nothing else -- no prose, no code fence, "
    "no explanation. It must validate against this JSON Schema:\n{schema}"
)

REPAIR_INSTRUCTION = (
    "Your previous reply did not validate against the required schema.\n"
    "Validation error:\n{error}\n\n"
    "Reply again with only the corrected JSON object."
)


class BaseLLMClient(abc.ABC):
    """Shared plumbing: the repair loop and the prompted-JSON fallback.

    Adapters implement :meth:`_complete` (and override
    :meth:`complete_structured` when the provider can do better than
    prompting).
    """

    caps: Caps
    model: str

    def __init__(self, model: str, max_repair_retries: int = 1) -> None:
        self.model = model
        self.max_repair_retries = max_repair_retries

    @property
    def name(self) -> str:
        return f"{self.caps.provider}:{self.model}"

    @abc.abstractmethod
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
    ) -> Completion: ...

    async def complete(
        self,
        *,
        messages: list[Message],
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> Completion:
        return await self._complete(
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=None,
            response_schema=None,
            seed=seed,
        )

    async def propose_tool_call(
        self,
        *,
        tools: list[ToolSpec],
        messages: list[Message],
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> Completion:
        """Ask the model to *propose* tool calls. Nothing is executed here (D4)."""
        if not self.caps.tool_calling:
            raise LLMUnavailableError(
                f"{self.name} does not support tool calling; "
                "route this agent to a tool-capable provider."
            )
        return await self._complete(
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            response_schema=None,
            seed=seed,
        )

    async def complete_structured[ModelT: BaseModel](
        self,
        *,
        schema: type[ModelT],
        messages: list[Message],
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> StructuredResult[ModelT]:
        """Return a validated instance of ``schema``, repairing if we must.

        Every agent contract in D2 flows through here. The returned completion
        records the enforcement tier and repair count so a weak provider shows
        up in the trace as a weak provider.
        """
        json_schema = json_schema_for(schema)
        native = self.caps.structured_output is not Enforcement.PROMPTED

        convo = list(messages)
        effective_system = system
        if not native:
            instruction = SCHEMA_INSTRUCTION.format(schema=json.dumps(json_schema, indent=2))
            effective_system = f"{system}\n\n{instruction}" if system else instruction

        last_error = ""
        raw_text = ""
        for attempt in range(self.max_repair_retries + 1):
            completion = await self._complete(
                system=effective_system,
                messages=convo,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=None,
                response_schema=json_schema if native else None,
                seed=seed,
            )
            raw_text = completion.text
            try:
                payload = json.loads(extract_json_object(raw_text))
                value = schema.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)
                convo = [
                    *convo,
                    Message(role="assistant", content=raw_text),
                    Message(role="user", content=REPAIR_INSTRUCTION.format(error=last_error)),
                ]
                continue
            completion.repair_attempts = attempt
            return StructuredResult[schema](value=value, completion=completion)  # type: ignore[valid-type]

        raise ContractViolationError(
            f"{self.name} failed to satisfy {schema.__name__} after "
            f"{self.max_repair_retries + 1} attempts: {last_error}",
            raw=raw_text,
            attempts=self.max_repair_retries + 1,
        )

    async def aclose(self) -> None:
        """Release provider HTTP resources. Override where needed."""
        return None
