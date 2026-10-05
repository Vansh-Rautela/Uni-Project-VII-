"""The provider-agnostic LLM layer.

The interesting assertions here are about *contract adherence*: a provider
that cannot constrain decoding must still either produce a valid agent
contract or fail loudly. Silently returning a default would let a weak model
look like a working one, which is the failure mode the architecture is meant
to expose.
"""

from __future__ import annotations

import json
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from app.core.llm.base import (
    ContractViolationError,
    Enforcement,
    Message,
    ToolSpec,
    extract_json_object,
    json_schema_for,
)
from app.core.llm.fake import FakeLLM, fake_tool_call, synthesize
from app.core.llm.registry import LLMRegistry, parse_spec


class Inner(BaseModel):
    score: float


class RoutingPlan(BaseModel):
    """Mirrors the shape of a real agent contract."""

    agent: Literal["knowledge", "task", "analysis"]
    rationale: str
    detail: Inner
    tags: list[str] = Field(default_factory=list)


# --- schema translation ---------------------------------------------------


def test_nested_models_are_inlined() -> None:
    """Providers reject $ref/$defs to varying degrees, so refs are inlined."""
    schema = json_schema_for(RoutingPlan)
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(schema)
    assert schema["properties"]["detail"]["properties"]["score"]["type"] == "number"


def test_objects_get_additional_properties_false() -> None:
    schema = json_schema_for(RoutingPlan)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["detail"]["additionalProperties"] is False


def test_closed_value_fields_become_enums() -> None:
    """Literal -> enum is what makes a weak local model pick a real agent name
    instead of inventing one; see docs/DECISIONS.md."""
    assert json_schema_for(RoutingPlan)["properties"]["agent"]["enum"] == [
        "knowledge",
        "task",
        "analysis",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('Sure!\n```json\n{"a": 1}\n```\n', '{"a": 1}'),
        ('Here you go: {"a": {"b": 2}} -- hope that helps', '{"a": {"b": 2}}'),
        ('{"a": "}"}', '{"a": "}"}'),  # brace inside a string must not end it
        ('{"a": "x\\"}"}', '{"a": "x\\"}"}'),  # escaped quote inside a string
    ],
)
def test_json_is_recovered_from_chatty_output(raw: str, expected: str) -> None:
    assert extract_json_object(raw) == expected


# --- FakeLLM --------------------------------------------------------------


def test_synthesize_satisfies_required_fields() -> None:
    value = synthesize(RoutingPlan)
    assert isinstance(value, RoutingPlan)
    assert value.agent == "knowledge"  # first Literal option


async def test_auto_fill_serves_unscripted_structured_calls() -> None:
    result = await FakeLLM().complete_structured(
        schema=RoutingPlan, messages=[Message(role="user", content="anything")]
    )
    assert isinstance(result.value, RoutingPlan)
    assert result.completion.repair_attempts == 0


async def test_scripted_response_is_returned_verbatim() -> None:
    plan = RoutingPlan(agent="task", rationale="creates a task", detail=Inner(score=0.9))
    result = await FakeLLM(scripted=[plan]).complete_structured(
        schema=RoutingPlan, messages=[Message(role="user", content="x")]
    )
    assert result.value.agent == "task"
    assert result.value.detail.score == 0.9


async def test_responses_can_be_bound_to_an_utterance() -> None:
    llm = FakeLLM().on("reminder", "SET_REMINDER").on("summar", "SUMMARISE")
    first = await llm.complete(messages=[Message(role="user", content="Set a reminder for it")])
    second = await llm.complete(messages=[Message(role="user", content="Summarise the contract")])
    assert first.text == "SET_REMINDER"
    assert second.text == "SUMMARISE"


async def test_malformed_output_is_repaired_within_budget() -> None:
    llm = FakeLLM(malformed_attempts=1, max_repair_retries=1)
    result = await llm.complete_structured(
        schema=RoutingPlan, messages=[Message(role="user", content="x")]
    )
    assert result.completion.repair_attempts == 1


async def test_repair_prompt_carries_the_validation_error() -> None:
    llm = FakeLLM(malformed_attempts=1, max_repair_retries=1)
    await llm.complete_structured(schema=RoutingPlan, messages=[Message(role="user", content="x")])
    repair_turn = llm.calls[-1].messages[-1]
    assert repair_turn.role == "user"
    assert "did not validate" in repair_turn.content


async def test_exhausted_repair_budget_fails_loudly() -> None:
    """Never return a silent default: an unmet contract must surface."""
    llm = FakeLLM(malformed_attempts=99, max_repair_retries=1)
    with pytest.raises(ContractViolationError) as exc:
        await llm.complete_structured(
            schema=RoutingPlan, messages=[Message(role="user", content="x")]
        )
    assert exc.value.attempts == 2
    assert exc.value.raw  # the offending payload is kept for the trace


async def test_tool_calls_are_proposals_only() -> None:
    llm = FakeLLM(scripted=[[fake_tool_call("create_task", title="Review lease")]])
    completion = await llm.propose_tool_call(
        tools=[ToolSpec(name="create_task", description="create", input_schema={})],
        messages=[Message(role="user", content="add a task")],
    )
    assert [c.name for c in completion.tool_calls] == ["create_task"]
    assert completion.tool_calls[0].arguments == {"title": "Review lease"}


async def test_prompted_providers_get_the_schema_in_the_system_prompt() -> None:
    llm = FakeLLM(enforcement=Enforcement.PROMPTED)
    await llm.complete_structured(
        schema=RoutingPlan,
        system="You route requests.",
        messages=[Message(role="user", content="x")],
    )
    system = llm.calls[0].system or ""
    assert "You route requests." in system
    assert "JSON Schema" in system
    assert llm.calls[0].had_response_schema is False


async def test_native_providers_get_the_schema_out_of_band() -> None:
    llm = FakeLLM(enforcement=Enforcement.NATIVE_STRICT)
    await llm.complete_structured(
        schema=RoutingPlan,
        system="You route requests.",
        messages=[Message(role="user", content="x")],
    )
    assert llm.calls[0].had_response_schema is True
    assert "JSON Schema" not in (llm.calls[0].system or "")


# --- registry -------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("ollama:qwen2.5:7b-instruct", ("ollama", "qwen2.5:7b-instruct")),
        ("anthropic:claude-opus-5", ("anthropic", "claude-opus-5")),
        ("groq:llama-3.3-70b", ("groq", "llama-3.3-70b")),
    ],
)
def test_spec_splits_on_the_first_colon_only(spec: str, expected: tuple[str, str]) -> None:
    """Model names contain colons; splitting on all of them loses the tag."""
    assert parse_spec(spec) == expected


@pytest.mark.parametrize("spec", ["qwen2.5", "nosuchprovider:model", "anthropic:"])
def test_bad_specs_are_rejected(spec: str) -> None:
    with pytest.raises(ValueError, match="provider"):
        parse_spec(spec)


def test_registry_reuses_one_client_per_spec(registry: LLMRegistry) -> None:
    assert registry.get("fake:fake-1") is registry.get("fake:fake-1")


def test_every_agent_slot_resolves(registry: LLMRegistry) -> None:
    routes = registry.configured_routes()
    assert set(routes) == {
        "supervisor",
        "knowledge",
        "task",
        "analysis",
        "verification",
        "nlp",
        "memory",
    }
    assert all(v == "fake:fake-1" for v in routes.values())


def test_ollama_needs_no_credential(registry: LLMRegistry) -> None:
    """A fully local configuration is a valid configuration."""
    status = registry.credential_status()
    assert status["ollama"] is True
    assert status["anthropic"] is False
