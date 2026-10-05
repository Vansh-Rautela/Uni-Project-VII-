"""Embedding interface and the two implementations (Section 7).

Lifecycle role: the Knowledge/RAG layer's only route to vectors, and the
long-term memory layer's route to similarity.

Two implementations, chosen by config:

``sentence-transformers:BAAI/bge-small-en-v1.5`` (default, 384-d)
    In-process, deterministic, no network hop. Requires the optional ``[ml]``
    dependency group.
``ollama:nomic-embed-text`` (768-d)
    Free and already local, but a *different dimensionality*. pgvector's HNSW
    index needs a fixed column width, so switching embedder is a migration
    plus a full re-ingest -- not a runtime flag. ``verify_dimension`` fails
    loudly rather than letting a mismatch corrupt a retrieval eval.
"""

from __future__ import annotations

import abc
import hashlib
from typing import ClassVar, Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class BaseEmbedder(abc.ABC):
    name: str
    dim: int

    def __init__(self) -> None:
        self._cache: dict[str, list[float]] = {}
        self.cache_enabled = True

    @staticmethod
    def cache_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @abc.abstractmethod
    async def _embed_uncached(self, texts: list[str]) -> list[list[float]]: ...

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed with a content-hash cache (Section 15: cache embeddings)."""
        if not self.cache_enabled:
            return await self._embed_uncached(texts)
        keys = [self.cache_key(t) for t in texts]
        missing = [t for t, k in zip(texts, keys, strict=True) if k not in self._cache]
        if missing:
            fresh = await self._embed_uncached(missing)
            for text, vector in zip(missing, fresh, strict=True):
                self._cache[self.cache_key(text)] = vector
        return [self._cache[k] for k in keys]

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Default. Normalised vectors, so pgvector cosine distance is exact."""

    def __init__(
        self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None
    ) -> None:
        super().__init__()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is in the optional [ml] group: `uv sync --extra ml`"
            ) from exc
        # `device` is explicit because this machine's 4 GB GPU is shared with a
        # local LLM: loading a second small model there can fail the whole
        # request for no latency benefit worth having.
        self._model = SentenceTransformer(model_name, device=device)
        self.name = f"sentence-transformers:{model_name}"
        # Renamed in sentence-transformers 3.x; support both.
        get_dim = (
            getattr(self._model, "get_embedding_dimension", None)
            or self._model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim() or 0)

    async def _embed_uncached(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vectors]


class OllamaEmbedder(BaseEmbedder):
    """Local via Ollama. Already downloaded; different dimensionality."""

    DIMS: ClassVar[dict[str, int]] = {"nomic-embed-text": 768}

    def __init__(
        self, model_name: str = "nomic-embed-text", host: str = "http://localhost:11434"
    ) -> None:
        super().__init__()
        import ollama

        self._client = ollama.AsyncClient(host=host)
        self._model_name = model_name
        self.name = f"ollama:{model_name}"
        self.dim = self.DIMS.get(model_name.split(":")[0], 768)

    async def _embed_uncached(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embed(model=self._model_name, input=texts)
        return [list(map(float, v)) for v in response.embeddings]


class HashingEmbedder(BaseEmbedder):
    """Deterministic, dependency-free embedder for CI.

    Not semantic -- it is a hashed bag of character trigrams. It exists so the
    tool layer, chunker and repository tests can run without torch. Never use
    it for a reported retrieval number; the eval harness refuses to.
    """

    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.name = f"hashing:{dim}"
        self.dim = dim

    async def _embed_uncached(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dim
            lowered = text.lower()
            for i in range(max(len(lowered) - 2, 1)):
                gram = lowered[i : i + 3]
                idx = int(hashlib.md5(gram.encode()).hexdigest()[:8], 16) % self.dim
                vector[idx] += 1.0
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            out.append([v / norm for v in vector])
        return out


def build_embedder(
    spec: str,
    *,
    ollama_host: str = "http://localhost:11434",
    device: str | None = None,
) -> BaseEmbedder:
    provider, _, model = spec.partition(":")
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model or "BAAI/bge-small-en-v1.5", device=device)
    if provider == "ollama":
        return OllamaEmbedder(model or "nomic-embed-text", host=ollama_host)
    if provider == "hashing":
        return HashingEmbedder(int(model) if model else 384)
    raise ValueError(f"unknown embedder spec {spec!r}")


class EmbeddingDimensionMismatch(RuntimeError):
    pass


def verify_dimension(embedder: BaseEmbedder, configured_dim: int) -> None:
    """Fail loudly: a silent mismatch would corrupt every retrieval number."""
    if embedder.dim != configured_dim:
        raise EmbeddingDimensionMismatch(
            f"{embedder.name} produces {embedder.dim}-d vectors but "
            f"embedding_dim is {configured_dim}. The chunks.embedding column has a "
            "fixed width: change embedding_dim, run the migration, and re-ingest."
        )
