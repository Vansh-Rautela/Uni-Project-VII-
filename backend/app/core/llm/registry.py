"""Resolve a ``provider:model`` string to a client, and cache it.

Lifecycle role: every agent asks the registry for *its* model (D2:
"the model for each agent is configurable per agent"). The registry is the
boundary past which the rest of the application cannot tell which provider it
is talking to.
"""

from __future__ import annotations

from app.core.config import Settings
from app.core.llm.base import BaseLLMClient, LLMUnavailableError

PROVIDERS = ("anthropic", "groq", "gemini", "ollama", "fake")

AGENT_SLOTS = (
    "supervisor",
    "knowledge",
    "task",
    "analysis",
    "verification",
    "nlp",
    "memory",
)


def parse_spec(spec: str) -> tuple[str, str]:
    """``"ollama:qwen2.5:7b-instruct"`` -> ``("ollama", "qwen2.5:7b-instruct")``.

    Split on the *first* colon only -- model names contain colons.
    """
    provider, _, model = spec.partition(":")
    provider = provider.strip().lower()
    if not model:
        raise ValueError(f"model spec must be 'provider:model', got {spec!r}")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
    return provider, model.strip()


class LLMRegistry:
    """Lazily builds and caches one client per distinct ``provider:model``."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._clients: dict[str, BaseLLMClient] = {}

    def get(self, spec: str) -> BaseLLMClient:
        if spec not in self._clients:
            self._clients[spec] = self._build(spec)
        return self._clients[spec]

    def for_agent(self, agent: str) -> BaseLLMClient:
        return self.get(self._settings.model_for(agent))

    def register(self, spec: str, client: BaseLLMClient) -> None:
        """Inject a client -- how tests put a ``FakeLLM`` behind every agent."""
        self._clients[spec] = client

    def _build(self, spec: str) -> BaseLLMClient:
        provider, model = parse_spec(spec)
        s = self._settings
        retries = s.llm_max_repair_retries

        if provider == "anthropic":
            from app.core.llm.anthropic_client import AnthropicClient

            key = s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None
            return AnthropicClient(
                model, api_key=key, timeout=s.llm_timeout_seconds, max_repair_retries=retries
            )
        if provider == "groq":
            from app.core.llm.groq_client import GroqClient

            key = s.groq_api_key.get_secret_value() if s.groq_api_key else None
            return GroqClient(
                model, api_key=key, timeout=s.llm_timeout_seconds, max_repair_retries=retries
            )
        if provider == "gemini":
            from app.core.llm.gemini_client import GeminiClient

            key = s.gemini_api_key.get_secret_value() if s.gemini_api_key else None
            return GeminiClient(model, api_key=key, max_repair_retries=retries)
        if provider == "ollama":
            from app.core.llm.ollama_client import OllamaClient

            return OllamaClient(
                model,
                host=s.ollama_host,
                timeout=s.llm_timeout_seconds,
                max_repair_retries=retries,
            )
        if provider == "fake":
            from app.core.llm.fake import FakeLLM

            return FakeLLM(model, max_repair_retries=retries)
        raise LLMUnavailableError(f"no adapter for provider {provider!r}")

    def configured_routes(self) -> dict[str, str]:
        """Which ``provider:model`` each agent slot resolves to. For traces."""
        return {slot: self._settings.model_for(slot) for slot in AGENT_SLOTS}

    def credential_status(self) -> dict[str, bool]:
        """Which providers have credentials. Reported by /health, honestly."""
        s = self._settings
        return {
            "anthropic": s.anthropic_api_key is not None,
            "groq": s.groq_api_key is not None,
            "gemini": s.gemini_api_key is not None,
            "ollama": True,  # local, no credential
            "fake": True,
        }

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()
