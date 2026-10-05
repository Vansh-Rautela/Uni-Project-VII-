"""Configuration for every layer of the request lifecycle.

Lifecycle role: single source of truth. Nothing else in the codebase reads
``os.environ``. Every ablation in eval/ is driven by the flags on
:class:`AblationFlags`, so a run's configuration is fully recoverable from the
settings object that produced it (requirement: Section 12, Section 15).

Secrets are read from the environment only; no key has a default value.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]

NlpVariant = Literal["rule", "tfidf", "llm", "finetuned", "hybrid"]
GroundingChecker = Literal["llm", "nli"]


class AblationFlags(BaseModel):
    """Every switch Section 12's ablation table needs.

    The default value of every field is the *full system*. An ablation run
    flips exactly one group of flags, so a diff against the defaults is a
    complete description of the ablation.
    """

    # 2. No long-term memory
    long_term_memory: bool = True
    # 3. No short-term context or reference resolution
    short_term_context: bool = True
    reference_resolution: bool = True
    # 4. No verification
    action_verification: bool = True
    grounding_verification: bool = True
    # 5. No retrieval threshold (always answer)
    retrieval_threshold: bool = True
    # 6. Single-agent baseline: False routes everything to one monolith agent
    #    holding the union of all allowlists (see tools/executor.py).
    multi_agent: bool = True
    # 7. NLP variants
    nlp_intent_variant: NlpVariant = "hybrid"
    nlp_entity_variant: NlpVariant = "finetuned"
    # RAG stage switches (Section 7: "make each stage switchable by config")
    rag_hybrid_search: bool = False
    rag_rerank: bool = False
    # Which grounding checker implementation to compare (Section 9)
    grounding_checker: GroundingChecker = "llm"

    def diff_from_full(self) -> dict[str, object]:
        """What this ablation changed relative to the full system."""
        full = AblationFlags()
        return {
            name: getattr(self, name)
            for name in type(self).model_fields
            if getattr(self, name) != getattr(full, name)
        }


class RagSettings(BaseModel):
    chunk_tokens: int = 320
    chunk_overlap_tokens: int = 64
    retrieval_k: int = 6
    rerank_k: int = 20
    # Main hallucination control (Section 7). Tuned on validation queries only.
    sufficiency_min_similarity: float = 0.35
    sufficiency_min_chunks: int = 1
    max_upload_bytes: int = 20 * 1024 * 1024
    allowed_upload_suffixes: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")


class MemorySettings(BaseModel):
    short_term_window_turns: int = 8
    summarise_after_turns: int = 8
    long_term_top_k: int = 3
    long_term_min_similarity: float = 0.45
    long_term_max_content_chars: int = 400


class VerificationSettings(BaseModel):
    max_retries: int = 2  # Section 9: "at most two retries"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"


class NlpSettings(BaseModel):
    artifacts_dir: Path = REPO_ROOT / "nlp" / "artifacts"
    # Hybrid fallback: below this confidence, defer to the LLM (Section 5.4).
    # Tuned on validation data only.
    hybrid_confidence_threshold: float = 0.75
    ambiguity_threshold: float = 0.5
    default_timezone: str = "Asia/Kolkata"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    env: Literal["local", "test", "ci"] = "local"
    log_level: str = "INFO"
    log_json: bool = True

    # --- auth (Section 3 default: JWT + per-user isolation) ---
    jwt_secret: SecretStr = SecretStr("dev-only-change-me")
    jwt_algorithm: str = "HS256"
    jwt_access_ttl_minutes: int = 60 * 12
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)
    chat_rate_limit_per_minute: int = 20

    # --- database (D5: one datastore) ---
    database_url: str = "postgresql+psycopg://uni@127.0.0.1:5433/uni_dev"

    # --- LLM routing: "provider:model" per agent (D2) ---
    llm_default: str = "ollama:qwen2.5:7b-instruct"
    llm_supervisor: str | None = None
    llm_knowledge: str | None = None
    llm_task: str | None = None
    llm_analysis: str | None = None
    llm_verification: str | None = None
    llm_nlp: str | None = None
    llm_memory: str | None = None
    llm_timeout_seconds: float = 120.0
    llm_max_repair_retries: int = 1

    # --- provider credentials: env only, no defaults ---
    anthropic_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    ollama_host: str = "http://localhost:11434"

    # --- embeddings ---
    embedder: str = "sentence-transformers:BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_cache_enabled: bool = True

    rag: RagSettings = Field(default_factory=RagSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    verification: VerificationSettings = Field(default_factory=VerificationSettings)
    nlp: NlpSettings = Field(default_factory=NlpSettings)
    ablation: AblationFlags = Field(default_factory=AblationFlags)

    seed: int = 20251005

    @field_validator("llm_default")
    @classmethod
    def _must_look_like_provider_model(cls, v: str) -> str:
        if ":" not in v:
            raise ValueError(
                "llm_default must be 'provider:model' "
                f"(e.g. 'ollama:qwen2.5:7b-instruct'), got {v!r}"
            )
        return v

    def model_for(self, agent: str) -> str:
        """Resolve the ``provider:model`` string for one agent (D2)."""
        override = getattr(self, f"llm_{agent}", None)
        return override or self.llm_default

    @property
    def sync_database_url(self) -> str:
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Tests and ablation runs mutate the environment, then call this."""
    get_settings.cache_clear()
