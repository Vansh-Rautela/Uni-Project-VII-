"""Inference wrappers for the fine-tuned models, and the hybrid fallback.

Lifecycle role: the runtime half of the NLP layer. Loads the artifacts
produced by ``nlp/train/`` and serves them in the request path.

**The hybrid policy (Section 5.4).** The fine-tuned classifier answers when
its confidence clears a threshold; otherwise the request defers to the LLM.
This exists because of a measured tradeoff, not a preference: on this
project's test split the fine-tuned model reaches macro-F1 ~0.84 in ~8 ms and
the LLM reaches ~0.90 in ~1400 ms. Deferring only the uncertain minority buys
most of the accuracy for a small fraction of the latency.

The threshold is tuned on **validation only** and recorded in the manifest.

Loading is lazy and failure is non-fatal: a missing artifact degrades the
layer to its LLM path rather than preventing the API from starting, and
``/health`` reports which models are actually loaded.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.nlp.schema_bridge import Span

log = get_logger(__name__)

INTENTS: tuple[str, ...] = (
    "ask_document_question",
    "extract_information",
    "summarise",
    "compare_documents",
    "create_task",
    "update_task",
    "list_tasks",
    "set_reminder",
    "analyse_tasks",
    "chitchat_or_other",
)


@dataclass
class IntentResult:
    intent: str
    confidence: float
    distribution: dict[str, float]
    source: str
    latency_ms: float = 0.0
    deferred: bool = False


@dataclass
class EntityResult:
    spans: list[Span] = field(default_factory=list)
    source: str = "none"
    latency_ms: float = 0.0


class ModelUnavailable(RuntimeError):
    """The artifact is missing or could not be loaded."""


class _LazyModel:
    """Loads a transformer artifact once, on first use, thread-safely."""

    def __init__(self, directory: Path, kind: str) -> None:
        self._directory = directory
        self._kind = kind
        self._lock = threading.Lock()
        self._loaded = False
        self._model: Any = None
        self._tokenizer: Any = None
        self._error: str | None = None

    @property
    def available(self) -> bool:
        self._ensure()
        return self._model is not None

    @property
    def error(self) -> str | None:
        self._ensure()
        return self._error

    @property
    def manifest(self) -> dict[str, Any] | None:
        path = self._directory / "manifest.json"
        if not path.exists():
            return None
        try:
            loaded: dict[str, Any] = json.loads(path.read_text())
            return loaded
        except Exception:
            return None

    def _ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if not (self._directory / "config.json").exists():
                self._error = f"no artifact at {self._directory}; run `make train-nlp`"
                return
            try:
                import torch
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoModelForTokenClassification,
                    AutoTokenizer,
                )

                loader = (
                    AutoModelForSequenceClassification
                    if self._kind == "sequence"
                    else AutoModelForTokenClassification
                )
                self._tokenizer = AutoTokenizer.from_pretrained(self._directory)
                self._model = loader.from_pretrained(self._directory)
                self._model.eval()
                # The first CPU forward pass pays one-time dispatcher and
                # kernel initialisation costs. Run it while loading so the
                # first user request has the same latency profile as later
                # requests. The result is deliberately discarded.
                warmup = self._tokenizer(
                    "warm up",
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                )
                with torch.inference_mode():
                    self._model(**warmup).logits
                # CPU inference: a 66M-parameter model answers in single-digit
                # milliseconds, and keeping the GPU free matters more here --
                # on this machine it is shared with the local LLM.
                self._torch = torch
                log.info("nlp_model_loaded", kind=self._kind, path=str(self._directory))
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                self._model = None
                log.warning("nlp_model_unavailable", kind=self._kind, error=self._error)

    def require(self) -> tuple[Any, Any, Any]:
        self._ensure()
        if self._model is None:
            raise ModelUnavailable(self._error or "model not loaded")
        return self._model, self._tokenizer, self._torch


class IntentClassifier:
    """Fine-tuned sequence classifier."""

    def __init__(self, directory: Path) -> None:
        self._lazy = _LazyModel(directory, "sequence")

    @property
    def available(self) -> bool:
        return self._lazy.available

    @property
    def error(self) -> str | None:
        return self._lazy.error

    @property
    def manifest(self) -> dict[str, Any] | None:
        return self._lazy.manifest

    def predict(self, text: str) -> IntentResult:
        model, tokenizer, torch = self._lazy.require()
        started = time.perf_counter()
        encoded = tokenizer(text, truncation=True, max_length=64, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        probabilities = torch.softmax(logits, dim=-1).tolist()
        labels = [model.config.id2label[i] for i in range(len(probabilities))]
        distribution = dict(zip(labels, probabilities, strict=True))
        best = max(distribution.items(), key=lambda kv: kv[1])
        return IntentResult(
            intent=best[0],
            confidence=round(best[1], 4),
            distribution={k: round(v, 4) for k, v in distribution.items()},
            source="finetuned",
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class EntityTagger:
    """Fine-tuned token classifier, decoded back to character spans."""

    def __init__(self, directory: Path) -> None:
        self._lazy = _LazyModel(directory, "token")

    @property
    def available(self) -> bool:
        return self._lazy.available

    @property
    def error(self) -> str | None:
        return self._lazy.error

    @property
    def manifest(self) -> dict[str, Any] | None:
        return self._lazy.manifest

    def predict(self, text: str) -> EntityResult:
        model, tokenizer, torch = self._lazy.require()
        started = time.perf_counter()
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=64,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        offsets = [tuple(o) for o in encoded.pop("offset_mapping")[0].tolist()]
        special = encoded.pop("special_tokens_mask")[0].tolist()
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        tags = [model.config.id2label[int(i)] for i in logits.argmax(dim=-1)]
        return EntityResult(
            spans=decode_spans(text, tags, offsets, special),
            source="finetuned",
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def decode_spans(
    text: str, tags: list[str], offsets: list[tuple[int, int]], special: list[int]
) -> list[Span]:
    """BIO tags over tokens -> character spans.

    Mirrors ``nlp/train/entities.decode_spans``; an ``I-`` with no open span
    of its label opens one, because dropping those understates recall for a
    mistake that costs the consumer nothing.
    """
    spans: list[Span] = []
    label: str | None = None
    start = end = 0

    def flush() -> None:
        nonlocal label
        if label is not None:
            stripped = text[start:end].rstrip()
            if stripped.strip():
                spans.append(
                    Span(label=label, start=start, end=start + len(stripped), text=stripped)
                )
        label = None

    for index, tag in enumerate(tags):
        if index >= len(offsets) or special[index]:
            continue
        token_start, token_end = offsets[index]
        if token_start == token_end:
            continue
        if tag == "O":
            flush()
            continue
        prefix, _, tag_label = tag.partition("-")
        if prefix == "B" or tag_label != label:
            flush()
            label, start, end = tag_label, token_start, token_end
        else:
            end = token_end
    flush()
    return spans


def artifacts_dir(settings: Settings) -> Path:
    return Path(settings.nlp.artifacts_dir)
