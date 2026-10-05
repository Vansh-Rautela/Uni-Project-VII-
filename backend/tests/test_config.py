"""Config: per-agent model routing (D2) and ablation flags (Section 12)."""

from __future__ import annotations

import pytest

from app.core.config import AblationFlags, Settings


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type,call-arg]


def test_agent_without_override_uses_default() -> None:
    s = _settings(llm_default="ollama:qwen2.5:7b-instruct")
    assert s.model_for("supervisor") == "ollama:qwen2.5:7b-instruct"


def test_per_agent_override_wins() -> None:
    """D2: 'the model for each agent is configurable per agent'."""
    s = _settings(llm_default="ollama:llama3.2:latest", llm_supervisor="anthropic:claude-opus-5")
    assert s.model_for("supervisor") == "anthropic:claude-opus-5"
    assert s.model_for("knowledge") == "ollama:llama3.2:latest"


def test_default_spec_must_name_a_provider() -> None:
    with pytest.raises(ValueError, match="provider:model"):
        _settings(llm_default="qwen2.5")


def test_flag_defaults_describe_the_full_system() -> None:
    """An ablation is defined by its diff from the defaults, so the defaults
    must be the complete system."""
    assert AblationFlags().diff_from_full() == {}


def test_ablation_diff_names_only_what_changed() -> None:
    no_memory = AblationFlags(long_term_memory=False)
    assert no_memory.diff_from_full() == {"long_term_memory": False}

    single_agent = AblationFlags(multi_agent=False, grounding_checker="nli")
    assert single_agent.diff_from_full() == {"multi_agent": False, "grounding_checker": "nli"}


def test_secrets_are_not_printed() -> None:
    secret = "super-secret-value-that-is-long-enough-1234"
    s = _settings(jwt_secret=secret)
    assert secret not in str(s)
    assert s.jwt_secret.get_secret_value() == secret


def test_short_jwt_secret_is_rejected() -> None:
    """RFC 7518 3.2: a sub-32-char HMAC key makes HS256 brute-forceable."""
    with pytest.raises(ValueError, match="at least 32 characters"):
        _settings(jwt_secret="too-short")


def test_generated_secret_is_long_enough() -> None:
    assert len(_settings().jwt_secret.get_secret_value()) >= 32
