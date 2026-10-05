"""Retrieval evaluation: Precision@K, Recall@K, and the unsupported-answer rate.

Lifecycle role: the Phase 4 gate, and the measurement that chunking and the
retrieval stages are tuned against.

**Gold passages are identified by content, not by chunk id.** Chunk ids are
assigned at ingestion and change the moment chunking is re-tuned, so a gold
set keyed on them would invalidate itself every time it was used for its
purpose. A retrieved chunk counts as gold when it contains the snippet.

**Two question classes, measured separately.** Answerable questions give
Precision@K and Recall@K. Unanswerable ones -- deliberately on-topic, naming
a document in the corpus but asking about something it does not contain --
give the unsupported-answer rate. That second class is the one that matters:
off-topic questions are easy to reject, and a system evaluated only on those
looks far safer than it is.

Runs against a scratch database and the real embedder; no HTTP, no agents.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import sqlalchemy as sa
import yaml
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import REPO_ROOT, AblationFlags, RagSettings, Settings
from app.core.embedder import build_embedder
from app.core.llm.registry import LLMRegistry
from app.db.repositories import ChunkRepository, DocumentRepository, UserRepository
from app.rag.fusion import CrossEncoderReranker
from app.rag.ingestion import IngestionService
from app.rag.retrieval import Retriever

CORPUS = REPO_ROOT / "eval" / "retrieval" / "corpus"
QUESTIONS = REPO_ROOT / "eval" / "retrieval" / "questions.yaml"
RESULTS = REPO_ROOT / "eval" / "results"
DSN = "postgresql+psycopg://uni@127.0.0.1:5433/uni_eval"
#: The embedder and reranker are small; keeping them off the GPU leaves it for
#: the local LLM and makes the sweep reproducible on a machine without one.
EVAL_DEVICE = os.environ.get("EVAL_DEVICE", "cpu")


@dataclass
class Config:
    """One retrieval configuration to measure."""

    name: str
    chunk_tokens: int = 320
    overlap_tokens: int = 64
    k: int = 6
    hybrid: bool = False
    rerank: bool = False
    judge: bool = False


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    gold_total: int = 0
    gold_found: int = 0
    relevant_retrieved: int = 0
    retrieved: int = 0
    #: 1-based rank of the first gold chunk; 0 when none was retrieved.
    first_gold_rank: int = 0
    top_similarity: float = 0.0
    sufficient: bool = False
    signals: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.relevant_retrieved / self.retrieved if self.retrieved else 0.0

    @property
    def recall(self) -> float:
        return self.gold_found / self.gold_total if self.gold_total else 0.0

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_gold_rank if self.first_gold_rank else 0.0


@dataclass
class ConfigResult:
    config: Config
    questions: list[QuestionResult] = field(default_factory=list)
    ingest_seconds: float = 0.0
    search_ms_mean: float = 0.0
    chunks_indexed: int = 0

    @property
    def answerable(self) -> list[QuestionResult]:
        return [q for q in self.questions if q.answerable]

    @property
    def unanswerable(self) -> list[QuestionResult]:
        return [q for q in self.questions if not q.answerable]

    def metrics(self) -> dict[str, Any]:
        answerable = self.answerable
        unanswerable = self.unanswerable
        precision = sum(q.precision for q in answerable) / len(answerable) if answerable else 0.0
        recall = sum(q.recall for q in answerable) / len(answerable) if answerable else 0.0
        # The share of answerable questions where every gold snippet was found.
        complete = sum(1 for q in answerable if q.recall >= 1.0)
        # The headline safety number: unanswerable questions answered anyway.
        unsupported = sum(1 for q in unanswerable if q.sufficient)
        answered_when_supported = sum(1 for q in answerable if q.sufficient)
        hit_at_1 = sum(1 for q in answerable if q.first_gold_rank == 1)
        mrr = sum(q.reciprocal_rank for q in answerable) / len(answerable) if answerable else 0.0
        return {
            "hit_at_1": round(hit_at_1 / len(answerable), 4) if answerable else 0.0,
            "mrr": round(mrr, 4),
            "precision_at_k": round(precision, 4),
            "recall_at_k": round(recall, 4),
            "full_recall_rate": round(complete / len(answerable), 4) if answerable else 0.0,
            "unsupported_answer_rate": (
                round(unsupported / len(unanswerable), 4) if unanswerable else 0.0
            ),
            "answered_when_supported": (
                round(answered_when_supported / len(answerable), 4) if answerable else 0.0
            ),
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "chunks_indexed": self.chunks_indexed,
            "search_ms_mean": round(self.search_ms_mean, 1),
            "ingest_seconds": round(self.ingest_seconds, 1),
        }


def load_questions() -> list[dict[str, Any]]:
    return list(yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"])


def settings_for(config: Config) -> Settings:
    return Settings(
        env="test",
        log_json=False,
        log_level="WARNING",
        # Overridable so the harness can point at a user-level Ollama on a
        # non-default port without touching the project's .env.
        llm_default=os.environ.get("EVAL_JUDGE_MODEL", "ollama:qwen2.5:7b-instruct"),
        ollama_host=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"),
        embedder="sentence-transformers:BAAI/bge-small-en-v1.5",
        database_url=DSN,
        rag=RagSettings(
            chunk_tokens=config.chunk_tokens,
            chunk_overlap_tokens=config.overlap_tokens,
            retrieval_k=config.k,
            sufficiency_judge_enabled=config.judge,
        ),
        ablation=AblationFlags(rag_hybrid_search=config.hybrid, rag_rerank=config.rerank),
        _env_file=None,
    )


async def measure(
    config: Config,
    questions: list[dict[str, Any]],
    engine: Any,
    embedder: Any,
    reranker_cache: dict[str, Any],
) -> ConfigResult:
    settings = settings_for(config)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    result = ConfigResult(config=config)

    async with engine.begin() as conn:
        await conn.execute(sa.text("TRUNCATE users, documents, chunks RESTART IDENTITY CASCADE"))

    judge = None
    if config.judge:
        try:
            judge = LLMRegistry(settings).get(settings.llm_default)
        except Exception as exc:
            print(f"    sufficiency judge unavailable: {exc}")
    reranker = None
    if config.rerank:
        # One instance across the sweep: reloading a cross-encoder per
        # configuration is what exhausted the GPU.
        if settings.rag.rerank_model not in reranker_cache:
            reranker_cache[settings.rag.rerank_model] = CrossEncoderReranker(
                settings.rag.rerank_model, device=EVAL_DEVICE
            )
        reranker = reranker_cache[settings.rag.rerank_model]

    started = time.perf_counter()
    async with maker() as session:
        user = await UserRepository(session).create(
            f"retrieval-{uuid.uuid4().hex[:8]}@example.com", "x"
        )
        await session.commit()
        service = IngestionService(
            DocumentRepository(session),
            ChunkRepository(session),
            embedder,
            settings,
            REPO_ROOT / "var" / "eval-retrieval",
        )
        for path in sorted(CORPUS.glob("*.md")):
            _, chunks = await service.ingest(user.id, path.name, path.read_bytes())
            result.chunks_indexed += chunks
        await session.commit()
        user_id = user.id
    result.ingest_seconds = time.perf_counter() - started

    latencies: list[float] = []
    async with maker() as session:
        retriever = Retriever(
            ChunkRepository(session),
            DocumentRepository(session),
            embedder,
            settings,
            judge=judge,
            reranker=reranker,
        )
        for question in questions:
            answerable = question.get("answerable", True)
            gold = question.get("gold", [])
            search_started = time.perf_counter()
            found = await retriever.search(user_id, question["question"], k=config.k)
            latencies.append((time.perf_counter() - search_started) * 1000)

            texts = [c.text for c in found.chunks]
            relevant = sum(1 for t in texts if any(g in t for g in gold))
            gold_found = sum(1 for g in gold if any(g in t for t in texts))
            first_rank = next((i + 1 for i, t in enumerate(texts) if any(g in t for g in gold)), 0)
            result.questions.append(
                QuestionResult(
                    id=question["id"],
                    question=question["question"],
                    answerable=answerable,
                    gold_total=len(gold),
                    gold_found=gold_found,
                    relevant_retrieved=relevant,
                    retrieved=len(found.chunks),
                    first_gold_rank=first_rank,
                    top_similarity=round(found.top_score, 4),
                    sufficient=found.sufficient,
                    signals=found.decision.signals if found.decision else [],
                )
            )

    result.search_ms_mean = sum(latencies) / len(latencies) if latencies else 0.0
    if judge is not None:
        await judge.aclose()
    return result


#: The corpus holds ~22 chunks, so K=6 retrieves more than a quarter of it and
#: recall saturates: every configuration scores the same and the sweep
#: measures nothing. K=2 is where ranking differences actually show.
CONFIGS: list[Config] = [
    Config("baseline K=6", chunk_tokens=320, overlap_tokens=64),
    Config("baseline K=2", chunk_tokens=320, overlap_tokens=64, k=2),
    Config("chunk 160, K=2", chunk_tokens=160, overlap_tokens=32, k=2),
    Config("chunk 240, K=2", chunk_tokens=240, overlap_tokens=48, k=2),
    Config("chunk 480, K=2", chunk_tokens=480, overlap_tokens=96, k=2),
    Config("no overlap, K=2", chunk_tokens=320, overlap_tokens=0, k=2),
    Config("+ hybrid, K=2", k=2, hybrid=True),
    Config("+ rerank, K=2", k=2, rerank=True),
    Config("+ hybrid + rerank, K=2", k=2, hybrid=True, rerank=True),
    Config("+ judge, K=6", judge=True),
    Config("+ hybrid + rerank + judge, K=6", hybrid=True, rerank=True, judge=True),
]


async def main_async(args: argparse.Namespace) -> int:
    questions = load_questions()
    engine = create_async_engine(DSN, poolclass=None)
    configs = CONFIGS
    if args.only:
        configs = [c for c in CONFIGS if c.name in set(args.only)]
    if args.skip_judge:
        configs = [c for c in configs if not c.judge]

    print(f"{len(questions)} questions, {len(configs)} configuration(s)\n")
    # Built once. The sweep varies chunking and retrieval stages, not the
    # embedder, and loading it per configuration is both slow and -- on a 4 GB
    # GPU shared with a local LLM -- fatal.
    embedder = build_embedder(settings_for(configs[0]).embedder, device=EVAL_DEVICE)
    reranker_cache: dict[str, Any] = {}

    results: list[ConfigResult] = []
    for config in configs:
        print(f"  {config.name}")
        result = await measure(config, questions, engine, embedder, reranker_cache)
        results.append(result)
        m = result.metrics()
        print(
            f"    P@{config.k} {m['precision_at_k']:.3f}  R@{config.k} {m['recall_at_k']:.3f}  "
            f"full-recall {m['full_recall_rate']:.3f}  "
            f"unsupported {m['unsupported_answer_rate']:.3f}  "
            f"{m['search_ms_mean']:.0f} ms"
        )
    await engine.dispose()

    payload = {
        "questions": len(questions),
        "configs": [
            {
                "config": asdict(r.config),
                "metrics": r.metrics(),
                "per_question": [asdict(q) for q in r.questions],
            }
            for r in results
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "retrieval.md").write_text(render(results), encoding="utf-8")
    print("\nresults -> eval/results/retrieval.{json,md}")
    return 0


def render(results: list[ConfigResult]) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        "Produced by `make retrieval-eval`. Every number is from a real run against "
        "the real embedder and a live pgvector index.",
        "",
        "Gold passages are identified by **content**, not chunk id, so this set "
        "survives the chunking changes it exists to inform.",
        "",
        "## Configurations",
        "",
        "| Configuration | Hit@1 | MRR | P@K | R@K | Unsupported-answer rate "
        "| Answered when supported | Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        m = result.metrics()
        lines.append(
            f"| {result.config.name} | {m['hit_at_1']:.3f} | {m['mrr']:.3f} | "
            f"{m['precision_at_k']:.3f} | {m['recall_at_k']:.3f} | "
            f"**{m['unsupported_answer_rate']:.3f}** | "
            f"{m['answered_when_supported']:.3f} | {m['search_ms_mean']:.0f} ms |"
        )

    first = results[0].metrics() if results else {}
    lines += [
        "",
        f"Measured over **{first.get('n_answerable', 0)} answerable** and "
        f"**{first.get('n_unanswerable', 0)} unanswerable** questions.",
        "",
        "**Hit@1** is the share of answerable questions whose gold passage was ranked "
        "first, and **MRR** averages the reciprocal of that rank. Both are reported "
        "because **P@K is bounded here**: most questions have one gold passage, so "
        "with K=6 the highest achievable precision is 0.167 and the number says more "
        "about K than about the system.",
        "",
        "**Unsupported-answer rate** is the share of unanswerable questions the "
        "system answered anyway, and it is the number that matters most. The "
        "unanswerable questions are deliberately *on-topic*: each names a document "
        "in the corpus and asks about something that document does not contain, so "
        "both lexical and semantic similarity are high. Off-topic questions are easy "
        "to reject and a system evaluated only on those looks far safer than it is.",
        "",
        "**Answered when supported** is the other side of the same coin: a system "
        "that declines everything scores 0.000 on unsupported answers and is "
        "useless. Both columns have to be read together.",
        "",
    ]

    if results:
        best = min(
            results,
            key=lambda r: (r.metrics()["unsupported_answer_rate"], -r.metrics()["recall_at_k"]),
        )
        lines += [
            "## Failures worth reading",
            "",
            f"Per-question detail for **{best.config.name}**:",
            "",
            "| Question | Class | R | Top similarity | Answered | Signals |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
        for q in best.questions:
            interesting = (q.answerable and q.recall < 1.0) or (not q.answerable and q.sufficient)
            if not interesting:
                continue
            lines.append(
                f"| {q.question} | {'answerable' if q.answerable else 'unanswerable'} | "
                f"{q.recall:.2f} | {q.top_similarity:.3f} | "
                f"{'yes' if q.sufficient else 'no'} | {', '.join(q.signals)} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="configuration names to run")
    parser.add_argument("--skip-judge", action="store_true", help="skip LLM-judge configs")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
