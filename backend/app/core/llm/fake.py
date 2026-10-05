"""Deterministic stand-in LLM so CI needs no API key (Section 12).

Three capabilities the tests actually need:

1. **Scripting** -- queue exact responses, or bind them to a substring of the
   last user turn so a multi-turn scenario can be driven without caring about
   call order.
2. **Auto-fill** -- when nothing is scripted, synthesise a schema-valid
   instance so an integration test only scripts the calls it asserts on.
3. **Weak-provider simulation** -- ``malformed_attempts`` makes the first N
   structured calls return off-schema junk, which is how the repair loop in
   ``base.py`` and the honest-failure path get tested at all.
"""

from __future__ import annotations

import asyncio
import json
import types as pytypes
import uuid
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field

from app.core.llm.base import (
    BaseLLMClient,
    Caps,
    Completion,
    ContractViolationError,
    Enforcement,
    Message,
    StructuredResult,
    ToolCall,
    ToolSpec,
    Usage,
    json_schema_for,
)

ScriptedResponse = str | BaseModel | list[ToolCall] | Exception


class RecordedCall(BaseModel):
    system: str | None
    messages: list[Message]
    tool_names: list[str] = Field(default_factory=list)
    had_response_schema: bool = False


def synthesize(model: type[BaseModel]) -> BaseModel:
    """Build a minimal instance that satisfies ``model``.

    Used only by :class:`FakeLLM`; never on a real request path.
    """
    values: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        if not field.is_required():
            continue
        values[name] = _value_for(field.annotation)
    return model.model_validate(values)


def _value_for(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is Literal:
        return get_args(annotation)[0]
    if origin in (Union, pytypes.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _value_for(args[0]) if args else None
    if origin in (list, set, tuple):
        return []
    if origin is dict:
        return {}
    if isinstance(annotation, type):
        if issubclass(annotation, BaseModel):
            return synthesize(annotation)
        if issubclass(annotation, Enum):
            return next(iter(annotation)).value
        if issubclass(annotation, bool):
            return False
        if issubclass(annotation, int):
            return 0
        if issubclass(annotation, float):
            return 0.0
        if issubclass(annotation, str):
            return ""
    return None


class FakeLLM(BaseLLMClient):
    def __init__(
        self,
        model: str = "fake-1",
        *,
        scripted: list[ScriptedResponse] | None = None,
        auto_fill: bool = True,
        enforcement: Enforcement = Enforcement.NATIVE_STRICT,
        malformed_attempts: int = 0,
        latency_ms: float = 0.0,
        max_repair_retries: int = 1,
    ) -> None:
        super().__init__(model, max_repair_retries)
        self._queue: list[ScriptedResponse] = list(scripted or [])
        self._bound: list[tuple[str, ScriptedResponse]] = []
        self.auto_fill = auto_fill
        self.malformed_attempts = malformed_attempts
        self._malformed_served = 0
        self._pending_schema: type[BaseModel] | None = None
        self._latency_ms = latency_ms
        self.calls: list[RecordedCall] = []
        self.caps = Caps(
            provider="fake",
            structured_output=enforcement,
            tool_calling=True,
            supports_seed=True,
        )

    # --- scripting -----------------------------------------------------
    def script(self, *responses: ScriptedResponse) -> FakeLLM:
        self._queue.extend(responses)
        return self

    def on(self, substring: str, response: ScriptedResponse) -> FakeLLM:
        """Bind a response to a substring of the last user message."""
        self._bound.append((substring.lower(), response))
        return self

    def _next(
        self, messages: list[Message], wants: Literal["model", "text", "tools"]
    ) -> ScriptedResponse | None:
        """The next scripted response, matched by *contract* rather than position.

        Position-based scripting breaks every time the pipeline gains a call.
        The hybrid intent fallback made a low-confidence utterance eat the
        turn's scripted answer; memory extraction then shifted every script by
        one again. Matching by kind alone is still not enough, because two
        different structured contracts are in flight at once -- an intent
        prediction and a memory proposal are both "a model".

        So a structured call takes the first queued item that is an instance
        of the schema it is actually asking for. A test scripts "an intent and
        an answer" and stays correct however many other calls the lifecycle
        makes around them.
        """
        last_user = next((m.content.lower() for m in reversed(messages) if m.role == "user"), "")
        for i, (sub, response) in enumerate(self._bound):
            if sub in last_user:
                self._bound.pop(i)
                return response

        schema = self._pending_schema
        for i, response in enumerate(self._queue):
            kind = _kind_of(response)
            # A scripted exception is an injected failure: it applies to
            # whichever call comes next, not to one shape of call.
            if kind == "any":
                return self._queue.pop(i)
            if kind != wants:
                continue
            if wants == "model" and schema is not None and not isinstance(response, schema):
                continue  # a different contract's scripted response
            return self._queue.pop(i)
        # Nothing of the right kind: fall through to auto-fill rather than
        # returning a response that cannot satisfy this call.
        return None

    # --- interface -----------------------------------------------------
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
        """Remember the target schema so auto-fill also works for a provider
        simulated as :attr:`Enforcement.PROMPTED`, where the base class sends
        no schema to the provider at all.
        """
        self._pending_schema = schema
        try:
            return await super().complete_structured(
                schema=schema,
                messages=messages,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            )
        finally:
            self._pending_schema = None

    async def _complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        max_tokens: int,  # noqa: ARG002
        temperature: float | None,  # noqa: ARG002
        tools: list[ToolSpec] | None,
        response_schema: dict[str, Any] | None,
        seed: int | None,  # noqa: ARG002
    ) -> Completion:
        self.calls.append(
            RecordedCall(
                system=system,
                messages=list(messages),
                tool_names=[t.name for t in tools or []],
                had_response_schema=response_schema is not None,
            )
        )
        if self._latency_ms:
            await asyncio.sleep(self._latency_ms / 1000)

        wants_contract = response_schema is not None or self._pending_schema is not None
        if wants_contract and self._malformed_served < self.malformed_attempts:
            self._malformed_served += 1
            return self._completion(text='{"not": "a valid contract"}')

        wants: Literal["model", "text", "tools"] = (
            "tools" if tools else ("model" if wants_contract else "text")
        )
        response = self._next(messages, wants)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, BaseModel):
            return self._completion(text=response.model_dump_json())
        if isinstance(response, list):
            return self._completion(tool_calls=response)
        if isinstance(response, str):
            return self._completion(text=response)

        # Nothing scripted.
        if wants_contract:
            if not self.auto_fill:
                raise ContractViolationError(
                    "FakeLLM had no scripted response and auto_fill is off",
                    raw="",
                    attempts=1,
                )
            target = response_schema or json_schema_for(self._pending_schema)  # type: ignore[arg-type]
            return self._completion(text=json.dumps(_synthesize_from_schema(target)))
        return self._completion(text="")

    def _completion(
        self, *, text: str = "", tool_calls: list[ToolCall] | None = None
    ) -> Completion:
        return Completion(
            text=text,
            tool_calls=tool_calls or [],
            usage=Usage(input_tokens=1, output_tokens=1),
            provider="fake",
            model=self.model,
            enforcement=self.caps.structured_output,
            latency_ms=self._latency_ms,
            finish_reason="end_turn",
        )


def _kind_of(response: ScriptedResponse) -> str:
    if isinstance(response, Exception):
        return "any"
    if isinstance(response, BaseModel):
        return "model"
    if isinstance(response, list):
        return "tools"
    return "text"


def _synthesize_from_schema(schema: dict[str, Any]) -> Any:
    """Minimal JSON value satisfying an already-inlined JSON Schema."""
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    options: list[dict[str, Any]] = schema.get("anyOf") or schema.get("oneOf") or []
    if options:
        non_null = [o for o in options if o.get("type") != "null"]
        return _synthesize_from_schema(non_null[0] if non_null else options[0])
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        return {
            name: _synthesize_from_schema(properties[name])
            for name in schema.get("required", [])
            if name in properties
        }
    if kind == "array":
        return []
    if kind == "string":
        return ""
    if kind == "integer":
        return 0
    if kind == "number":
        return 0.0
    if kind == "boolean":
        return False
    return None


def fake_tool_call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=uuid.uuid4().hex[:12], name=name, arguments=arguments)
