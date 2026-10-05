"""Fine-tune a DistilBERT intent classifier.

Lifecycle role: the trained replacement for the keyword and TF-IDF baselines.

Trained on train, selected on validation macro-F1, reported on the frozen
test split -- which uses templates and entity values the model has never seen,
so the number measures generalisation rather than template recognition.
"""

from __future__ import annotations

import argparse
from typing import Any

from nlp.evaluate import intent_metrics
from nlp.train.common import (
    ARTIFACTS,
    BASE_MODEL,
    ID_TO_INTENT,
    INTENT_TO_ID,
    SEED,
    Manifest,
    encode_intents,
    load_splits,
    pick_device,
    set_seed,
)
from nlp.train.loop import TrainConfig, predict_logits, train_model

MODEL_DIR = ARTIFACTS / "intent"


def _macro_f1(model: Any, dataset: Any, device: str) -> float:
    logits = predict_logits(model, dataset, device)
    predicted = [ID_TO_INTENT[int(i)] for i in logits.argmax(dim=-1)]
    gold = [ID_TO_INTENT[int(dataset[i][2])] for i in range(len(dataset))]
    return intent_metrics(gold, predicted).macro_f1


def train(
    device: str = "auto", config: TrainConfig | None = None, quiet: bool = False
) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config = config or TrainConfig()
    device = pick_device(device)
    set_seed(config.seed)

    splits = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    datasets = {name: encode_intents(split, tokenizer) for name, split in splits.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(INTENT_TO_ID),
        id2label=ID_TO_INTENT,
        label2id=INTENT_TO_ID,
    )
    if not quiet:
        print(f"  intent: fine-tuning {BASE_MODEL} on {device} ({len(splits['train'])} examples)")

    result = train_model(
        model,
        datasets["train"],
        datasets["val"],
        device=device,
        config=config,
        score_fn=_macro_f1,
        quiet=quiet,
    )

    logits = predict_logits(model, datasets["test"], device)
    predicted = [ID_TO_INTENT[int(i)] for i in logits.argmax(dim=-1)]
    test_metrics = intent_metrics([e.intent for e in splits["test"]], predicted)
    val_logits = predict_logits(model, datasets["val"], device)
    val_metrics = intent_metrics(
        [e.intent for e in splits["val"]],
        [ID_TO_INTENT[int(i)] for i in val_logits.argmax(dim=-1)],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    metrics = {
        "test": test_metrics.to_json(),
        "val_accuracy": round(val_metrics.accuracy, 4),
        "val_macro_f1": round(val_metrics.macro_f1, 4),
        "best_epoch": result.best_epoch,
        "history": result.history,
    }
    Manifest(
        name="intent",
        base_model=BASE_MODEL,
        task="sequence-classification",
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
            f"  intent: test accuracy {test_metrics.accuracy:.3f}  "
            f"macro-F1 {test_metrics.macro_f1:.3f}  "
            f"(val {val_metrics.macro_f1:.3f}, {result.seconds:.0f}s)"
        )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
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
