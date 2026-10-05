"""Embedder interface, cache, and the dimension guard (Section 7)."""

from __future__ import annotations

import pytest

from app.core.embedder import (
    EmbeddingDimensionMismatch,
    HashingEmbedder,
    build_embedder,
    verify_dimension,
)


async def test_vectors_have_the_declared_dimension(embedder: HashingEmbedder) -> None:
    vectors = await embedder.embed(["the report is due on the 14th", "second"])
    assert [len(v) for v in vectors] == [384, 384]


async def test_vectors_are_normalised(embedder: HashingEmbedder) -> None:
    """pgvector cosine distance assumes unit vectors."""
    (vector,) = await embedder.embed(["the lease expires in March"])
    assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-6)


async def test_embedding_is_deterministic(embedder: HashingEmbedder) -> None:
    first = await embedder.embed_one("same text")
    second = await HashingEmbedder(384).embed_one("same text")
    assert first == second


async def test_repeated_text_is_served_from_cache(embedder: HashingEmbedder) -> None:
    calls: list[int] = []
    original = embedder._embed_uncached

    async def counting(texts: list[str]) -> list[list[float]]:
        calls.append(len(texts))
        return await original(texts)

    embedder._embed_uncached = counting  # type: ignore[method-assign]
    await embedder.embed(["a", "b"])
    await embedder.embed(["a", "b", "c"])
    assert calls == [2, 1]  # only "c" was computed the second time


def test_dimension_mismatch_is_fatal_not_a_warning() -> None:
    """A silent mismatch would corrupt every reported retrieval number."""
    with pytest.raises(EmbeddingDimensionMismatch, match="re-ingest"):
        verify_dimension(HashingEmbedder(768), 384)


def test_matching_dimension_passes() -> None:
    verify_dimension(HashingEmbedder(384), 384)


def test_unknown_spec_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown embedder"):
        build_embedder("word2vec:something")
