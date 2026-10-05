"""Fine-tune a DistilBERT token classifier for entity spans.

Lifecycle role: the trained replacement for the gazetteer baseline, and the
component with the most to prove. The gazetteer scores 1.000 on closed-class
tags and **0.000** on the open-class ones, because the test split holds its
entity values out of training. Recognising an unseen document name from its
context is exactly what a trained tagger should be able to do and a dictionary
cannot.

Predictions are decoded from BIO tags back to **character spans** using the
tokenizer's offsets, so training and evaluation speak the same units.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from nlp.evaluate import entity_metrics
from nlp.schema import Example, Span
from nlp.train.common import (
    ARTIFACTS,
    BASE_MODEL,
    ID_TO_TAG,
    SEED,
    TAG_TO_ID,
    Manifest,
    encode_entities,
    load_splits,
    pick_device,
    set_seed,
)
from nlp.train.loop import TrainConfig, train_model

MODEL_DIR = ARTIFACTS / "entities"


def decode_spans(
    text: str, tags: list[str], offsets: list[tuple[int, int]], special: list[int]
) -> list[Span]:
    """BIO tags over tokens -> character spans.

    An ``I-`` tag with no open span of the same label starts one anyway: the
    model sometimes omits the ``B-``, and discarding those would understate
    recall for a mistake that costs the consumer nothing.
    """
    spans: list[Span] = []
    current_label: str | None = None
    start = end = 0

    def flush() -> None:
        nonlocal current_label
        if current_label is not None:
            text_slice = text[start:end]
            if text_slice.strip():
                stripped = text_slice.rstrip()
                spans.append(
                    Span(
                        label=current_label,
                        start=start,
                        end=start + len(stripped),
                        text=stripped,
                    )
                )
        current_label = None

    for index, tag in enumerate(tags):
        if index >= len(offsets) or special[index]:
            continue
        token_start, token_end = offsets[index]
        if token_start == token_end:
            continue
        if tag == "O":
            flush()
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "B" or label != current_label:
            flush()
            current_label, start, end = label, token_start, token_end
        else:
            end = token_end
    flush()
    return spans


def predict_spans(
    model: Any, tokenizer: Any, texts: list[str], device: str, batch_size: int = 64
) -> list[list[Span]]:
    import torch

    model.eval()
    model.to(device)
    out: list[list[Span]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            truncation=True,
            padding="max_length",
            max_length=64,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(
                input_ids=encoded["input_ids"].to(device),
                attention_mask=encoded["attention_mask"].to(device),
            ).logits
        predicted = logits.argmax(dim=-1).cpu()
        for i, text in enumerate(chunk):
            out.append(
                decode_spans(
                    text,
                    [ID_TO_TAG[int(t)] for t in predicted[i]],
                    [tuple(o) for o in encoded["offset_mapping"][i].tolist()],
                    encoded["special_tokens_mask"][i].tolist(),
                )
            )
    return out


def _span_f1_factory(tokenizer: Any, examples: list[Example]) -> Callable[[Any, Any, str], float]:
    def score(model: Any, _dataset: Any, device: str) -> float:
        predicted = predict_spans(model, tokenizer, [e.text for e in examples], device)
        return entity_metrics([e.spans for e in examples], predicted).f1

    return score


def train(
    device: str = "auto", config: TrainConfig | None = None, quiet: bool = False
) -> dict[str, Any]:
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    config = config or TrainConfig(epochs=10, learning_rate=5e-5)
    device = pick_device(device)
    set_seed(config.seed)

    splits = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    datasets = {name: encode_entities(split, tokenizer) for name, split in splits.items()}

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=len(TAG_TO_ID), id2label=ID_TO_TAG, label2id=TAG_TO_ID
    )
    if not quiet:
        print(
            f"  entities: fine-tuning {BASE_MODEL} on {device} "
            f"({len(splits['train'])} examples, {len(TAG_TO_ID)} tags)"
        )

    result = train_model(
        model,
        datasets["train"],
        datasets["val"],
        device=device,
        config=config,
        score_fn=_span_f1_factory(tokenizer, splits["val"]),
        quiet=quiet,
    )

    test_predicted = predict_spans(model, tokenizer, [e.text for e in splits["test"]], device)
    test_metrics = entity_metrics([e.spans for e in splits["test"]], test_predicted)
    val_predicted = predict_spans(model, tokenizer, [e.text for e in splits["val"]], device)
    val_metrics = entity_metrics([e.spans for e in splits["val"]], val_predicted)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    metrics = {
        "test": test_metrics.to_json(),
        "val_f1": round(val_metrics.f1, 4),
        "best_epoch": result.best_epoch,
        "history": result.history,
    }
    Manifest(
        name="entities",
        base_model=BASE_MODEL,
        task="token-classification",
        seed=config.seed,
        device=device,
        train_size=len(splits["train"]),
        val_size=len(splits["val"]),
        test_size=len(splits["test"]),
        hyperparameters=vars(config),
        metrics=metrics,
        train_seconds=round(result.seconds, 1),
    ).write(MODEL_DIR)

    if not quiet:
        print(
            f"  entities: test F1 {test_metrics.f1:.3f} "
            f"(P {test_metrics.precision:.3f} R {test_metrics.recall:.3f})  "
            f"val F1 {val_metrics.f1:.3f}  ({result.seconds:.0f}s)"
        )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(
        args.device,
        TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
