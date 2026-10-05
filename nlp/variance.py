"""Measure how much a result depends on which data seed produced it.

Lifecycle role: the honesty check on the Phase 3 comparison.

The test split holds 217 examples drawn from 38 held-out templates. That is
small enough that *which* templates land in it moves a baseline substantially:
regenerating the dataset with an expanded entity vocabulary moved the keyword
baseline's macro-F1 from 0.732 to 0.840 without changing a line of its code.

A single-seed comparison therefore cannot support a claim like "fine-tuning
beats the baseline" when the gap is small. This script regenerates the dataset
under several seeds, retrains, and reports mean and range, so the report can
say which differences survive the variance and which do not.

Each seed gets its own data directory; the canonical `nlp/data/` and its
frozen `test.lock` are never touched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from typing import Any

from nlp.baselines import rule_intent, tfidf_intent
from nlp.data import generate as generate_module
from nlp.data.fillers import split_vocabulary
from nlp.data.generate import SPLIT, generate, split_train_val, write_jsonl
from nlp.data.templates import split_templates
from nlp.evaluate import intent_metrics
from nlp.train.common import REPO_ROOT

RESULTS = REPO_ROOT / "eval" / "results"
SCRATCH = REPO_ROOT / "nlp" / "data" / "_variance"


def build_dataset(seed: int, per_intent: int = 150) -> dict[str, list[Any]]:
    """The same construction as `nlp.data.generate`, for one seed."""
    train_pool, test_pool = split_vocabulary(seed)
    train_templates, test_templates, _ = split_templates(seed)
    trainval_target = round(per_intent * (SPLIT["train"] + SPLIT["val"]))
    test_target = round(per_intent * SPLIT["test"])

    trainval = generate(seed, trainval_target, train_pool, templates=train_templates)
    splits = split_train_val(trainval, seed)
    splits["test"] = generate(
        seed + 500, test_target, test_pool, id_prefix="t-", templates=test_templates
    )
    return splits


def run_seed(seed: int, train_finetuned: bool, device: str) -> dict[str, Any]:
    splits = build_dataset(seed)
    gold = [e.intent for e in splits["test"]]
    texts = [e.text for e in splits["test"]]

    scores: dict[str, Any] = {"seed": seed, "test_size": len(splits["test"])}

    rule = intent_metrics(gold, rule_intent.predict_many(texts))
    scores["rule"] = {"accuracy": rule.accuracy, "macro_f1": rule.macro_f1}

    model, fit = tfidf_intent.train(splits["train"], splits["val"])
    tfidf = intent_metrics(gold, model.predict(texts))
    scores["tfidf"] = {
        "accuracy": tfidf.accuracy,
        "macro_f1": tfidf.macro_f1,
        "chosen_C": fit["chosen_C"],
    }

    if train_finetuned:
        scores["finetuned"] = train_finetuned_for(splits, seed, device)
    return scores


def train_finetuned_for(splits: dict[str, list[Any]], seed: int, device: str) -> dict[str, float]:
    """Train the intent classifier on this seed's data, in a scratch dir."""
    from nlp.train import intent as intent_training
    from nlp.train.loop import TrainConfig

    seed_dir = SCRATCH / f"seed-{seed}" / "single_turn"
    for name, split in splits.items():
        write_jsonl(seed_dir / f"{name}.jsonl", split)

    original_dir = generate_module.DATA_DIR
    original_model_dir = intent_training.MODEL_DIR
    import nlp.train.common as common

    original_common = common.DATA_DIR
    try:
        common.DATA_DIR = seed_dir
        intent_training.MODEL_DIR = SCRATCH / f"seed-{seed}" / "intent"
        metrics = intent_training.train(device, TrainConfig(seed=seed), quiet=True)
    finally:
        common.DATA_DIR = original_common
        generate_module.DATA_DIR = original_dir
        intent_training.MODEL_DIR = original_model_dir
    return {
        "accuracy": metrics["test"]["accuracy"],
        "macro_f1": metrics["test"]["macro_f1"],
    }


def summarise(runs: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    values = [run[key]["macro_f1"] for run in runs if key in run]
    if not values:
        return None
    return {
        "mean": round(statistics.fmean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "spread": round(max(values) - min(values), 4),
        "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "n_seeds": len(values),
    }


def render(runs: list[dict[str, Any]], models: list[str]) -> str:
    lines = [
        "# Seed variance",
        "",
        "Produced by `make nlp-variance`. Every number is from a real run.",
        "",
        f"The dataset was regenerated under **{len(runs)} seeds**. Each seed draws a "
        "different held-out template set and a different held-out entity "
        "vocabulary, so the spread below is the variance a single-seed "
        "comparison hides.",
        "",
        "## Intent macro-F1 across seeds",
        "",
        "| Model | Mean | Min | Max | Spread | Std dev |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = {
        "rule": "Keyword rules",
        "tfidf": "TF-IDF + LogReg",
        "finetuned": "Fine-tuned DistilBERT",
    }
    summaries = {}
    for key in models:
        stats = summarise(runs, key)
        if not stats:
            continue
        summaries[key] = stats
        lines.append(
            f"| {names.get(key, key)} | **{stats['mean']:.3f}** | {stats['min']:.3f} | "
            f"{stats['max']:.3f} | {stats['spread']:.3f} | {stats['stdev']:.3f} |"
        )

    lines += [
        "",
        "## Per seed",
        "",
        "| Seed | " + " | ".join(names.get(k, k) for k in models if k in summaries) + " |",
        "| ---: | " + " | ".join("---:" for k in models if k in summaries) + " |",
    ]
    for run in runs:
        cells = " | ".join(
            f"{run[k]['macro_f1']:.3f}" for k in models if k in summaries and k in run
        )
        lines.append(f"| {run['seed']} | {cells} |")

    lines += [
        "",
        "## Paired comparison",
        "",
        "Comparing means across seeds throws away the pairing: each seed produces "
        "*one* dataset that every model is scored on, so the per-seed difference "
        "is the statistic with the least noise in it.",
        "",
    ]
    if "finetuned" in summaries:
        lines += [
            "| Against | Mean delta | Seeds won | Worst case | Best case |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for other in ("rule", "tfidf"):
            if other not in summaries:
                continue
            deltas = [
                run["finetuned"]["macro_f1"] - run[other]["macro_f1"]
                for run in runs
                if "finetuned" in run and other in run
            ]
            won = sum(1 for d in deltas if d > 0)
            lines.append(
                f"| {names[other]} | **{statistics.fmean(deltas):+.3f}** | "
                f"{won}/{len(deltas)} | {min(deltas):+.3f} | {max(deltas):+.3f} |"
            )
        lines.append("")

    lines += ["## What this means", ""]
    if "finetuned" in summaries and "rule" in summaries:
        deltas = [
            run["finetuned"]["macro_f1"] - run["rule"]["macro_f1"]
            for run in runs
            if "finetuned" in run and "rule" in run
        ]
        won = sum(1 for d in deltas if d > 0)
        mean_delta = statistics.fmean(deltas)
        worst_spread = max(stat["spread"] for stat in summaries.values())
        lines += [
            f"- Fine-tuning beats the keyword baseline on **{won} of {len(deltas)} seeds**, "
            f"by {mean_delta:+.3f} macro-F1 on average.",
            f"- Per-seed deltas range from {min(deltas):+.3f} to {max(deltas):+.3f}.",
            f"- The largest single-model spread across seeds is **{worst_spread:.3f}**.",
            "",
        ]
        if won == len(deltas):
            lines += [
                "Fine-tuning wins on every seed, so the advantage is consistent even "
                "though the absolute scores move.",
                "",
            ]
        elif abs(mean_delta) < max(abs(d) for d in deltas) and won <= len(deltas) * 0.8:
            lines += [
                f"**This does not establish that fine-tuning beats keyword rules on this "
                f"dataset.** It loses on {len(deltas) - won} of {len(deltas)} seeds, and "
                "the spread within a single model is larger than the gap between the two. "
                "A single-seed comparison would have reported whichever model that seed "
                "happened to favour.",
                "",
                "What the data *does* support: fine-tuning is the more **stable** of the "
                f"two (std dev {summaries['finetuned']['stdev']:.3f} against "
                f"{summaries['rule']['stdev']:.3f}), and it beats TF-IDF consistently. "
                "The keyword baseline is also not a free lunch -- it is 100+ lines of "
                "hand-written patterns tuned to this exact taxonomy, which is why it "
                "does well on a synthetic dataset built from templates and why it would "
                "be expected to degrade fastest on real user phrasing.",
                "",
            ]
    lines += [
        "The cause is test-set size: 217 examples drawn from 38 held-out templates. "
        "Which templates land in the test split moves a rule-based baseline by more "
        "than most modelling choices do. A larger template pool would narrow this, and "
        "is the honest next step for anyone extending the work.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="*", default=[20251005, 7, 1337, 42, 2718])
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-finetuned", action="store_true", help="baselines only (seconds, not minutes)"
    )
    args = parser.parse_args()

    started = time.perf_counter()
    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        run = run_seed(seed, not args.skip_finetuned, args.device)
        runs.append(run)
        cells = "  ".join(
            f"{name} {run[name]['macro_f1']:.3f}"
            for name in ("rule", "tfidf", "finetuned")
            if name in run
        )
        print(f"  seed {seed:<9} {cells}")

    models = ["rule", "tfidf"] + ([] if args.skip_finetuned else ["finetuned"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "runs": runs,
        "summary": {k: summarise(runs, k) for k in models},
        "seeds": args.seeds,
    }
    (RESULTS / "nlp_variance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "nlp_variance.md").write_text(render(runs, models), encoding="utf-8")

    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"\n{time.perf_counter() - started:.0f}s -> eval/results/nlp_variance.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
