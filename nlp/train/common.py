"""Shared training plumbing: data loading, encoding and the artifact manifest.

Lifecycle role: everything both fine-tuning scripts need. Keeping it in one
place means the intent classifier and the entity tagger see identical data and
identical seeding, so a difference between them is a difference in the task
rather than in the harness.

Every run writes a manifest recording base model, seed, data checksums, hyper-
parameters and measured scores. A reported number that cannot be traced to an
artifact is not reportable.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nlp.data.generate import read_jsonl
from nlp.data.stats import test_checksums
from nlp.schema import BIO_TAGS, INTENTS, Example

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "nlp" / "data" / "single_turn"
ARTIFACTS = REPO_ROOT / "nlp" / "artifacts"

BASE_MODEL = "distilbert-base-uncased"
SEED = 20251005

INTENT_TO_ID = {intent: i for i, intent in enumerate(INTENTS)}
ID_TO_INTENT = dict(enumerate(INTENTS))
TAG_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID_TO_TAG = dict(enumerate(BIO_TAGS))


def set_seed(seed: int = SEED) -> None:
    """Seed every source of randomness the training touches."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_splits() -> dict[str, list[Example]]:
    return {name: read_jsonl(DATA_DIR / f"{name}.jsonl") for name in ("train", "val", "test")}


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def encode_intents(examples: list[Example], tokenizer: Any, max_length: int = 64) -> Any:
    """Tokenise for sequence classification."""
    import torch
    from torch.utils.data import TensorDataset

    encoded = tokenizer(
        [e.text for e in examples],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    labels = torch.tensor([INTENT_TO_ID[e.intent] for e in examples])
    return TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)


def align_tags(example: Example, offsets: list[tuple[int, int]], special: list[int]) -> list[int]:
    """Character spans -> per-token BIO ids, using the tokenizer's own offsets.

    Alignment is done from offsets rather than from whitespace words because
    the model's subword boundaries are what it actually sees; aligning against
    anything else silently mislabels the first subword of a split token.

    Special tokens and padding get ``-100``, which the loss ignores.
    """
    tags = [TAG_TO_ID["O"]] * len(offsets)
    for index, (start, end) in enumerate(offsets):
        if special[index] or start == end:
            tags[index] = -100
            continue
        for span in example.spans:
            if start >= span.start and end <= span.end:
                opens = start == span.start or _first_in_span(offsets, special, index, span.start)
                prefix = "B" if opens else "I"
                tags[index] = TAG_TO_ID[f"{prefix}-{span.label}"]
                break
    return tags


def _first_in_span(
    offsets: list[tuple[int, int]], special: list[int], index: int, span_start: int
) -> bool:
    """True when no earlier real token already falls inside this span."""
    for i in range(index):
        if special[i]:
            continue
        start, end = offsets[i]
        if start >= span_start and end > start:
            return False
    return True


def encode_entities(examples: list[Example], tokenizer: Any, max_length: int = 64) -> Any:
    import torch
    from torch.utils.data import TensorDataset

    encoded = tokenizer(
        [e.text for e in examples],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )
    all_tags = [
        align_tags(
            example,
            [tuple(pair) for pair in encoded["offset_mapping"][i].tolist()],
            encoded["special_tokens_mask"][i].tolist(),
        )
        for i, example in enumerate(examples)
    ]
    return TensorDataset(encoded["input_ids"], encoded["attention_mask"], torch.tensor(all_tags))


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
    except Exception:
        return None


@dataclass
class Manifest:
    """What produced an artifact. Written beside the weights."""

    name: str
    base_model: str
    task: str
    seed: int
    device: str
    train_size: int
    val_size: int
    test_size: int
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    train_seconds: float = 0.0
    data_checksums: dict[str, str] = field(default_factory=dict)
    git_sha: str | None = None
    trained_at: str = ""

    def write(self, directory: Path) -> Path:
        self.git_sha = self.git_sha or git_sha()
        self.trained_at = self.trained_at or datetime.now(UTC).isoformat()
        self.data_checksums = self.data_checksums or test_checksums()
        path = directory / "manifest.json"
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path


def read_manifest(directory: Path) -> Manifest | None:
    path = directory / "manifest.json"
    if not path.exists():
        return None
    return Manifest(**json.loads(path.read_text()))
