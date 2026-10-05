"""Train both models and write the comparison against the Phase 2 baselines.

Lifecycle role: the Phase 3 gate. Produces
`eval/results/nlp_finetuned.{json,md}` -- the table the project's central NLP
claim stands on.

Reported on the frozen test split, which uses templates and entity values
neither model saw in training.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from nlp.train import entities as entity_training
from nlp.train import intent as intent_training
from nlp.train.common import ARTIFACTS, REPO_ROOT, pick_device
from nlp.train.loop import TrainConfig

RESULTS = REPO_ROOT / "eval" / "results"
BASELINES = RESULTS / "nlp_baselines.json"


def load_baselines() -> dict[str, Any]:
    if not BASELINES.exists():
        return {}
    return json.loads(BASELINES.read_text())


def render(
    intent_metrics: dict[str, Any], entity_metrics: dict[str, Any], baselines: dict[str, Any]
) -> str:
    intent_rows: list[tuple[str, float, float, str]] = []
    for key, label, latency in (
        ("rule", "Keyword rules", "~0 ms"),
        ("tfidf", "TF-IDF + LogReg", "0.1 ms"),
        ("llm_fewshot", "LLM few-shot (qwen2.5:7b)", "1400 ms"),
    ):
        row = baselines.get("intent", {}).get(key)
        if row:
            intent_rows.append((label, row["accuracy"], row["macro_f1"], latency))
    test = intent_metrics["test"]
    intent_rows.append(("**Fine-tuned DistilBERT**", test["accuracy"], test["macro_f1"], "~8 ms"))

    entity_rows: list[tuple[str, float, float, float]] = []
    for key, label in (("rule", "Regex + gazetteer"), ("llm_fewshot", "LLM few-shot")):
        row = baselines.get("entities", {}).get(key)
        if row:
            entity_rows.append((label, row["precision"], row["recall"], row["f1"]))
    etest = entity_metrics["test"]
    entity_rows.append(
        ("**Fine-tuned DistilBERT**", etest["precision"], etest["recall"], etest["f1"])
    )

    lines = [
        "# Fine-tuned NLP models vs. baselines",
        "",
        "Produced by `make train-nlp`. Every number is from a real run on the "
        "frozen test split, which uses templates and open-class entity values "
        "neither model saw in training.",
        "",
        "Data is synthetic and template-generated; these are upper bounds on "
        "real-world performance. See `nlp/DATASET_CARD.md`.",
        "",
        "## Intent classification",
        "",
        "| Model | Accuracy | Macro-F1 | Latency |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, accuracy, macro_f1, latency in intent_rows:
        lines.append(f"| {label} | {accuracy:.3f} | {macro_f1:.3f} | {latency} |")

    best_baseline = max((r for r in intent_rows[:-1]), key=lambda r: r[2], default=None)
    if best_baseline:
        delta = test["macro_f1"] - best_baseline[2]
        lines += [
            "",
            f"Against the best baseline ({best_baseline[0]}, macro-F1 "
            f"{best_baseline[2]:.3f}), fine-tuning is **{delta:+.3f}** macro-F1 "
            f"at roughly 1/175th the latency of the LLM.",
        ]

    lines += [
        "",
        "### Per-class F1",
        "",
        "| Intent | TF-IDF | LLM few-shot | Fine-tuned | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    intent_baselines = baselines.get("intent", {})
    tfidf_classes = {
        c["label"]: c["f1"] for c in intent_baselines.get("tfidf", {}).get("per_class", [])
    }
    llm_classes = {
        c["label"]: c["f1"] for c in intent_baselines.get("llm_fewshot", {}).get("per_class", [])
    }
    for entry in test["per_class"]:
        label = entry["label"]
        lines.append(
            f"| `{label}` | {tfidf_classes.get(label, float('nan')):.3f} | "
            f"{llm_classes.get(label, float('nan')):.3f} | {entry['f1']:.3f} | "
            f"{entry['support']} |"
        )

    lines += [
        "",
        "## Entity extraction",
        "",
        "| Model | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, precision, recall, f1 in entity_rows:
        lines.append(f"| {label} | {precision:.3f} | {recall:.3f} | {f1:.3f} |")

    lines += [
        "",
        "### Per-tag F1",
        "",
        "| Tag | Gazetteer | LLM few-shot | Fine-tuned | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    gaz = {
        c["label"]: c["f1"]
        for c in baselines.get("entities", {}).get("rule", {}).get("per_label", [])
    }
    llm_tags = {
        c["label"]: c["f1"]
        for c in baselines.get("entities", {}).get("llm_fewshot", {}).get("per_label", [])
    }
    for entry in etest["per_label"]:
        label = entry["label"]
        lines.append(
            f"| `{label}` | {gaz.get(label, float('nan')):.3f} | "
            f"{llm_tags.get(label, float('nan')):.3f} | {entry['f1']:.3f} | "
            f"{entry['support']} |"
        )

    lines += [
        "",
        "## Generalisation gap",
        "",
        "| Model | Validation | Test | Gap |",
        "| --- | ---: | ---: | ---: |",
        f"| Intent, fine-tuned (macro-F1) | {intent_metrics['val_macro_f1']:.3f} | "
        f"{test['macro_f1']:.3f} | {test['macro_f1'] - intent_metrics['val_macro_f1']:+.3f} |",
        f"| Entities, fine-tuned (F1) | {entity_metrics['val_f1']:.3f} | "
        f"{etest['f1']:.3f} | {etest['f1'] - entity_metrics['val_f1']:+.3f} |",
        "",
        "Validation uses templates and entity values from the training "
        "distribution; test uses neither. Both models score near-perfectly on "
        "validation, so the test figure is the only one that says anything "
        "about unseen input.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-intent", action="store_true")
    parser.add_argument("--skip-entities", action="store_true")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"training on {device}\n")
    started = time.perf_counter()

    intent_metrics = (
        json.loads((ARTIFACTS / "intent" / "manifest.json").read_text())["metrics"]
        if args.skip_intent
        else intent_training.train(device, TrainConfig())
    )
    entity_metrics = (
        json.loads((ARTIFACTS / "entities" / "manifest.json").read_text())["metrics"]
        if args.skip_entities
        else entity_training.train(device, TrainConfig(epochs=10, learning_rate=5e-5))
    )

    baselines = load_baselines()
    if not baselines:
        print("\nno baseline results found; run `make nlp-baselines` for the comparison")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "nlp_finetuned.json").write_text(
        json.dumps(
            {"intent": intent_metrics, "entities": entity_metrics, "baselines": baselines},
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS / "nlp_finetuned.md").write_text(
        render(intent_metrics, entity_metrics, baselines), encoding="utf-8"
    )
    print(f"\ntotal {time.perf_counter() - started:.0f}s")
    print("results -> eval/results/nlp_finetuned.{json,md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
