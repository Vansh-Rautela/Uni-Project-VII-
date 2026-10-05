"""Run every baseline and write the comparison, confusion matrix and errors.

Lifecycle role: the Phase 2 gate. Produces `eval/results/nlp_baselines.{json,md}`
from real runs; nothing in the report is typed by hand.

Reported on the **test** split, which uses held-out open-class entity values.
Validation numbers are printed alongside for exactly one reason: the gap
between them is the measurement that matters. A gazetteer scores 0.97 on
validation and far less on test, and only showing one of those would be
misleading.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from typing import Any

from app.core.config import REPO_ROOT, Settings
from app.core.llm.registry import LLMRegistry
from nlp.baselines import llm_entities, llm_intent, rule_entities, rule_intent, tfidf_intent
from nlp.data.generate import read_jsonl
from nlp.evaluate import (
    EntityMetrics,
    Example,
    IntentMetrics,
    confusion_table,
    entity_metrics,
    intent_metrics,
    render_confusion,
)

DATA_DIR = REPO_ROOT / "nlp" / "data" / "single_turn"
RESULTS_DIR = REPO_ROOT / "eval" / "results"


def load() -> dict[str, list[Example]]:
    return {name: read_jsonl(DATA_DIR / f"{name}.jsonl") for name in ("train", "val", "test")}


def error_rows(
    examples: list[Example], predicted: list[str], limit: int = 12
) -> list[dict[str, str]]:
    return [
        {
            "text": e.text,
            "gold": e.intent,
            "predicted": p,
            "style": e.style,
            "noisy": "yes" if e.source == "template+noise" else "no",
        }
        for e, p in zip(examples, predicted, strict=True)
        if e.intent != p
    ][:limit]


def breakdown(examples: list[Example], predicted: list[str], key: str) -> dict[str, str]:
    """Accuracy sliced by a property, with denominators."""
    groups: dict[str, list[bool]] = {}
    for example, prediction in zip(examples, predicted, strict=True):
        value = (
            example.style
            if key == "style"
            else ("noisy" if example.source == "template+noise" else "clean")
        )
        groups.setdefault(value, []).append(example.intent == prediction)
    return {
        name: f"{sum(hits) / len(hits):.3f} ({sum(hits)}/{len(hits)})"
        for name, hits in sorted(groups.items())
    }


async def run(args: argparse.Namespace) -> int:
    data = load()
    train, val, test = data["train"], data["val"], data["test"]
    if args.limit:
        test = test[: args.limit]
    print(f"train {len(train)}  val {len(val)}  test {len(test)}\n")

    results: dict[str, Any] = {
        "metadata": {
            "train_size": len(train),
            "val_size": len(val),
            "test_size": len(test),
            "reported_on": "test (held-out open-class entity vocabulary)",
            "seed": 20251005,
        },
        "intent": {},
        "entities": {},
        "errors": {},
        "breakdowns": {},
    }
    intent_models: dict[str, IntentMetrics] = {}
    entity_models: dict[str, EntityMetrics] = {}

    # --- rule intent ------------------------------------------------------
    started = time.perf_counter()
    predicted = rule_intent.predict_many([e.text for e in test])
    elapsed = (time.perf_counter() - started) * 1000
    metrics = intent_metrics([e.intent for e in test], predicted)
    intent_models["rule"] = metrics
    results["intent"]["rule"] = {**metrics.to_json(), "latency_ms_total": round(elapsed, 1)}
    results["errors"]["rule"] = error_rows(test, predicted)
    results["breakdowns"]["rule"] = {
        "by_style": breakdown(test, predicted, "style"),
        "by_noise": breakdown(test, predicted, "noise"),
    }
    val_metrics = intent_metrics(
        [e.intent for e in val], rule_intent.predict_many([e.text for e in val])
    )
    results["intent"]["rule"]["val_accuracy"] = round(val_metrics.accuracy, 4)
    print(f"rule         acc {metrics.accuracy:.3f}  macro-F1 {metrics.macro_f1:.3f}")

    # --- tf-idf intent ----------------------------------------------------
    started = time.perf_counter()
    model, fit_info = tfidf_intent.train(train, val)
    train_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    predicted = model.predict([e.text for e in test])
    elapsed = (time.perf_counter() - started) * 1000
    metrics = intent_metrics([e.intent for e in test], predicted)
    intent_models["tfidf"] = metrics
    results["intent"]["tfidf"] = {
        **metrics.to_json(),
        "latency_ms_total": round(elapsed, 1),
        "train_ms": round(train_ms, 1),
        **fit_info,
    }
    results["errors"]["tfidf"] = error_rows(test, predicted)
    results["breakdowns"]["tfidf"] = {
        "by_style": breakdown(test, predicted, "style"),
        "by_noise": breakdown(test, predicted, "noise"),
    }
    tfidf_intent.save(model)
    print(
        f"tfidf        acc {metrics.accuracy:.3f}  macro-F1 {metrics.macro_f1:.3f}  "
        f"(C={fit_info['chosen_C']}, val {fit_info['val_accuracy']:.3f})"
    )

    # --- rule entities ----------------------------------------------------
    predicted_spans = rule_entities.predict_many([e.text for e in test])
    em = entity_metrics([e.spans for e in test], predicted_spans)
    entity_models["rule"] = em
    val_em = entity_metrics(
        [e.spans for e in val], rule_entities.predict_many([e.text for e in val])
    )
    results["entities"]["rule"] = {
        **em.to_json(),
        "val_f1": round(val_em.f1, 4),
        "note": (
            "gazetteer built from the TRAINING vocabulary only; the val score "
            "is on seen values and the test score on held-out ones"
        ),
    }
    print(f"rule-ent     F1 {em.f1:.3f} (test, unseen values)  val F1 {val_em.f1:.3f} (seen)")

    # --- LLM baselines ----------------------------------------------------
    if not args.skip_llm:
        settings = Settings(_env_file=None, llm_default=args.model)
        client = LLMRegistry(settings).get(args.model)
        print(f"\nLLM baseline via {client.name} ({client.caps.structured_output}) ...")

        started = time.perf_counter()
        predicted, stats = await llm_intent.predict_many(
            client, [e.text for e in test], train, concurrency=args.concurrency
        )
        elapsed = (time.perf_counter() - started) * 1000
        metrics = intent_metrics([e.intent for e in test], predicted)
        intent_models["llm_fewshot"] = metrics
        results["intent"]["llm_fewshot"] = {
            **metrics.to_json(),
            "latency_ms_total": round(elapsed, 1),
            "latency_ms_per_example": round(elapsed / max(len(test), 1), 1),
            "model": client.name,
            "enforcement": str(client.caps.structured_output),
            **{k: v for k, v in stats.items()},
        }
        results["errors"]["llm_fewshot"] = error_rows(test, predicted)
        results["breakdowns"]["llm_fewshot"] = {
            "by_style": breakdown(test, predicted, "style"),
            "by_noise": breakdown(test, predicted, "noise"),
        }
        print(
            f"llm_fewshot  acc {metrics.accuracy:.3f}  macro-F1 {metrics.macro_f1:.3f}  "
            f"({elapsed / len(test):.0f}ms/example, {stats['failures']} failures)"
        )

        started = time.perf_counter()
        predicted_spans, estats = await llm_entities.predict_many(
            client, [e.text for e in test], train, concurrency=args.concurrency
        )
        elapsed = (time.perf_counter() - started) * 1000
        em = entity_metrics([e.spans for e in test], predicted_spans)
        entity_models["llm_fewshot"] = em
        results["entities"]["llm_fewshot"] = {
            **em.to_json(),
            "latency_ms_total": round(elapsed, 1),
            "model": client.name,
            **{k: v for k, v in estats.items()},
        }
        print(
            f"llm-ent      F1 {em.f1:.3f}  ({elapsed / len(test):.0f}ms/example, "
            f"{estats['dropped']} predictions not found in the text)"
        )
        await client.aclose()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "nlp_baselines.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (RESULTS_DIR / "nlp_baselines.md").write_text(
        render(results, intent_models, test), encoding="utf-8"
    )
    print("\nresults -> eval/results/nlp_baselines.{json,md}")
    return 0


def render(
    results: dict[str, Any],
    intent_models: dict[str, IntentMetrics],
    test: list[Example],
) -> str:
    meta = results["metadata"]
    lines = [
        "# NLP baselines",
        "",
        "Produced by `make nlp-baselines`. Every number is from a real run.",
        "",
        f"- Train **{meta['train_size']}**, validation **{meta['val_size']}**, "
        f"test **{meta['test_size']}**",
        f"- Reported on: {meta['reported_on']}",
        "- Data is synthetic and template-generated. These are **upper bounds** "
        "on real-world performance; see `nlp/DATASET_CARD.md`.",
        "",
        "## Intent classification",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 | Latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    names = {"rule": "Keyword rules", "tfidf": "TF-IDF + LogReg", "llm_fewshot": "LLM few-shot"}
    for key, label in names.items():
        row = results["intent"].get(key)
        if not row:
            continue
        per_example = row.get(
            "latency_ms_per_example", row["latency_ms_total"] / max(meta["test_size"], 1)
        )
        lines.append(
            f"| {label} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
            f"{row['weighted_f1']:.3f} | {per_example:.1f} ms/ex |"
        )

    lines += [
        "",
        "### Per-class F1",
        "",
        "| Intent | "
        + " | ".join(names[k] for k in names if k in results["intent"])
        + " | Support |",
        "| --- | " + " | ".join("---:" for k in names if k in results["intent"]) + " | ---: |",
    ]
    present = [k for k in names if k in results["intent"]]
    first = results["intent"][present[0]]["per_class"]
    for i, entry in enumerate(first):
        cells = " | ".join(f"{results['intent'][k]['per_class'][i]['f1']:.3f}" for k in present)
        lines.append(f"| `{entry['label']}` | {cells} | {entry['support']} |")

    best = max(intent_models.items(), key=lambda kv: kv[1].macro_f1)
    lines += [
        "",
        f"### Confusion matrix — {names[best[0]]} (best macro-F1)",
        "",
        "Rows are gold, columns predicted.",
        "",
        "```",
        render_confusion(best[1]),
        "```",
        "",
        "### Most frequent confusions",
        "",
        "| Model | Gold | Predicted | Count |",
        "| --- | --- | --- | ---: |",
    ]
    for key in present:
        for gold, predicted, count in confusion_table(intent_models[key], top=4):
            lines.append(f"| {names[key]} | `{gold}` | `{predicted}` | {count} |")

    lines += [
        "",
        "## Entity extraction",
        "",
        "| Model | Precision | Recall | F1 | Note |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    entity_names = {"rule": "Regex + gazetteer", "llm_fewshot": "LLM few-shot"}
    for key, label in entity_names.items():
        row = results["entities"].get(key)
        if not row:
            continue
        note = ""
        if key == "rule":
            note = f"val F1 {row['val_f1']:.3f} on *seen* values"
        elif row.get("dropped"):
            note = f"{row['dropped']} predicted strings absent from the utterance"
        lines.append(
            f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {note} |"
        )

    if "rule" in results["entities"]:
        rule_row = results["entities"]["rule"]
        lines += [
            "",
            f"The gazetteer scores **{rule_row['val_f1']:.3f}** on validation (entity values it "
            f"has seen) and **{rule_row['f1']:.3f}** on test (values held out of training). That "
            "gap is the measurement: without held-out values, entity extraction on this data is "
            "a dictionary lookup and a trained tagger would have nothing to improve on.",
            "",
            "### Per-tag F1 (test)",
            "",
            "| Tag | "
            + " | ".join(entity_names[k] for k in entity_names if k in results["entities"])
            + " | Support |",
            "| --- | "
            + " | ".join("---:" for k in entity_names if k in results["entities"])
            + " | ---: |",
        ]
        present_e = [k for k in entity_names if k in results["entities"]]
        for i, entry in enumerate(results["entities"][present_e[0]]["per_label"]):
            cells = " | ".join(
                f"{results['entities'][k]['per_label'][i]['f1']:.3f}" for k in present_e
            )
            lines.append(f"| `{entry['label']}` | {cells} | {entry['support']} |")

    lines += ["", "## Error analysis", ""]
    for key in present:
        label = names[key]
        bd = results["breakdowns"][key]
        lines += [
            f"### {label}",
            "",
            f"Accuracy by style: {', '.join(f'{k} {v}' for k, v in bd['by_style'].items())}  ",
            f"Accuracy by noise: {', '.join(f'{k} {v}' for k, v in bd['by_noise'].items())}",
            "",
        ]
        rows = results["errors"][key]
        if not rows:
            lines += ["No errors on the test split.", ""]
            continue
        lines += [
            "| Utterance | Gold | Predicted | Style | Noisy |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in rows[:8]:
            text = row["text"].replace("|", "\\|")
            lines.append(
                f"| {text} | `{row['gold']}` | `{row['predicted']}` | "
                f"{row['style']} | {row['noisy']} |"
            )
        lines.append("")

    styles = Counter(e.style for e in test)
    lines += [
        "## Test split composition",
        "",
        f"Styles: {dict(styles)}  ",
        f"Noisy: {sum(1 for e in test if e.source == 'template+noise')} of {len(test)}  ",
        f"Multi-step: {sum(1 for e in test if e.is_multi_step)}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true", help="rule and TF-IDF only")
    parser.add_argument("--model", default="ollama:qwen2.5:7b-instruct")
    parser.add_argument("--limit", type=int, help="only the first N test examples")
    parser.add_argument("--concurrency", type=int, default=4)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
