"""Combining two ranked lists, and reranking one.

Lifecycle role: the optional retrieval stages. Both are switchable by config
so each can be ablated independently (Section 7).

**Fusion is by rank, not by score.** Cosine similarity lives on roughly
0.3-0.9 for a normalised sentence embedder; ``ts_rank_cd`` is unbounded and
usually under 0.1. Blending those numbers directly means whichever leg happens
to have the larger scale wins, and the weight is then compensating for units
rather than expressing a preference. Reciprocal rank fusion uses only
positions, so the weight means what it says.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

#: RRF's smoothing constant. 60 is the value from the original paper and is
#: not tuned here: at these list lengths the ranking is insensitive to it.
RRF_K = 60


@dataclass
class Ranked:
    chunk: Any
    score: float
    #: Where this chunk came from, for the trace.
    sources: tuple[str, ...] = ()


def reciprocal_rank_fusion(
    semantic: list[tuple[Any, float]],
    lexical: list[tuple[Any, float]],
    *,
    lexical_weight: float = 0.35,
    k: int = 10,
) -> list[Ranked]:
    """Merge a vector ranking and a lexical ranking.

    A chunk found by both legs is ranked above one found by either, which is
    the property that makes hybrid retrieval worth the second query.
    """
    scores: dict[uuid.UUID, float] = {}
    chunks: dict[uuid.UUID, Any] = {}
    sources: dict[uuid.UUID, set[str]] = {}

    for weight, ranking, name in (
        (1.0 - lexical_weight, semantic, "semantic"),
        (lexical_weight, lexical, "lexical"),
    ):
        for position, (chunk, _score) in enumerate(ranking):
            chunk_id = chunk.id
            chunks[chunk_id] = chunk
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + position + 1)
            sources.setdefault(chunk_id, set()).add(name)

    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    return [
        Ranked(chunk=chunks[cid], score=score, sources=tuple(sorted(sources[cid])))
        for cid, score in ordered[:k]
    ]


class CrossEncoderReranker:
    """Reorders candidates by a cross-encoder's relevance score.

    A bi-encoder embeds query and passage separately, so it can only measure
    whether they are *about* the same thing. A cross-encoder reads the pair
    together and can tell whether the passage actually answers the question --
    which is precisely the distinction a similarity threshold cannot make
    (docs/DECISIONS.md #50).

    Loaded lazily and failure is non-fatal: reranking is an optional stage and
    a missing model degrades retrieval to its fused order rather than failing
    the request.
    """

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None
        self._error: str | None = None
        self._loaded = False

    @property
    def available(self) -> bool:
        self._ensure()
        return self._model is not None

    @property
    def error(self) -> str | None:
        self._ensure()
        return self._error

    def _ensure(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name, device=self._device)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"

    def rerank(self, query: str, candidates: list[Ranked], k: int) -> list[Ranked]:
        self._ensure()
        if self._model is None or not candidates:
            return candidates[:k]
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        rescored = [
            Ranked(chunk=c.chunk, score=float(s), sources=(*c.sources, "reranked"))
            for c, s in zip(candidates, scores, strict=True)
        ]
        return sorted(rescored, key=lambda r: -r.score)[:k]
