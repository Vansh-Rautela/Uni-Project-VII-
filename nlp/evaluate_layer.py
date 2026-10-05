"""Evaluate the runtime NLP components: references, temporal, ambiguity.

Lifecycle role: the half of the Phase 3 gate that the intent/entity
comparison does not cover. These components are not classifiers, so they need
their own labelled sets and their own metrics.

* **Reference resolution** -- accuracy on `nlp/data/multi_turn`, measured for
  the rule resolver and (optionally) the LLM rewrite, so the specification's
  "evaluate both" is a number rather than an assertion.
* **Temporal normalisation** -- accuracy on the `DATE_TIME_EXPR` spans in the
  test split, against a fixed reference time.
* **Ambiguity detection** -- precision and recall on `nlp/data/ambiguity`,
  plus a breakdown by which signal fired, because an aggregate cannot say
  whether the detector works for the right reason.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.core.config import REPO_ROOT, Settings
from app.core.llm.registry import LLMRegistry
from app.nlp.ambiguity import detect
from app.nlp.models import EntityTagger
from app.nlp.reference import LLMRewriteResolver, RuleResolver, SalientEntity
from app.nlp.schema_bridge import Span
from app.nlp.temporal import normalise
from nlp.data.generate import read_jsonl

DATA = REPO_ROOT / "nlp" / "data"
RESULTS = REPO_ROOT / "eval" / "results"
#: Fixed so every run is reproducible. A Monday afternoon, which exercises
#: both the weekday rules and the "already past today" rule.
REFERENCE_NOW = datetime(2026, 10, 5, 14, 30, tzinfo=ZoneInfo("Asia/Kolkata"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def normalise_text(text: str) -> str:
    return " ".join(text.lower().replace(".", " ").replace(",", " ").split())


# --- reference resolution -------------------------------------------------


async def evaluate_references(
    dialogues: list[dict[str, Any]], resolvers: dict[str, Any]
) -> dict[str, Any]:
    """Resolution accuracy, scored three ways.

    * **exact** -- the produced query matches the gold standalone query.
    * **antecedent** -- the gold antecedent's text appears in the output. This
      is the metric that matters downstream: retrieval needs the right entity,
      not the exact phrasing.
    * **no residual pronoun** -- the output no longer contains a bare
      referring expression.
    """
    report: dict[str, Any] = {}
    for name, resolver in resolvers.items():
        exact = antecedent = cleared = 0
        by_kind: Counter[str] = Counter()
        kind_totals: Counter[str] = Counter()
        failures: list[dict[str, str]] = []
        started = time.perf_counter()

        for dialogue in dialogues:
            reference = dialogue["reference"]
            turns = dialogue["turns"]
            target = turns[reference["turn"]]
            history = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": t["text"]}
                for i, t in enumerate(turns[: reference["turn"]])
            ]
            salient = [
                SalientEntity(label=span["label"], text=span["text"], turn_index=index)
                for index, turn in enumerate(turns[: reference["turn"]])
                for span in turn["spans"]
            ]
            spans = [Span(**s) for s in target["spans"]]

            resolution = await resolver.resolve(
                target["text"], spans, target["intent"], salient, history
            )
            produced = normalise_text(resolution.standalone_query)
            gold = normalise_text(reference["resolved_query"])
            wanted = normalise_text(reference["antecedent_span"]["text"])
            kind = reference["kind"]
            kind_totals[kind] += 1

            if produced == gold:
                exact += 1
            if wanted and wanted in produced:
                antecedent += 1
                by_kind[kind] += 1
            elif len(failures) < 10:
                failures.append(
                    {
                        "turn": target["text"],
                        "expected": reference["resolved_query"],
                        "produced": resolution.standalone_query,
                        "kind": kind,
                    }
                )
            if not resolution.unresolved:
                cleared += 1

        total = len(dialogues)
        report[name] = {
            "n": total,
            "exact_match": round(exact / total, 4),
            "antecedent_recovered": round(antecedent / total, 4),
            "no_residual_reference": round(cleared / total, 4),
            "by_kind": {
                kind: f"{by_kind[kind]}/{kind_totals[kind]}" for kind in sorted(kind_totals)
            },
            "ms_per_dialogue": round((time.perf_counter() - started) * 1000 / total, 2),
            "failures": failures,
        }
    return report


# --- temporal -------------------------------------------------------------


def evaluate_temporal(examples: list[Any]) -> dict[str, Any]:
    """Resolution rate over every DATE_TIME_EXPR in the test split.

    There is no gold timestamp in the dataset -- labelling one per expression
    against a fixed "now" would duplicate what the table-driven unit tests
    already assert exactly. What this measures is coverage: the share of real
    expressions the normaliser can resolve at all, and which ones defeat it.
    """
    resolved = 0
    total = 0
    unresolved: Counter[str] = Counter()
    started = time.perf_counter()

    for example in examples:
        for span in example.spans:
            if span.label != "DATE_TIME_EXPR":
                continue
            total += 1
            outcome = normalise(span.text, REFERENCE_NOW)
            if outcome.resolved:
                resolved += 1
            else:
                unresolved[span.text] += 1

    return {
        "expressions": total,
        "resolved": resolved,
        "resolution_rate": round(resolved / total, 4) if total else 0.0,
        "us_per_expression": round((time.perf_counter() - started) * 1e6 / max(total, 1), 1),
        "unresolved": dict(unresolved.most_common(10)),
    }


# --- ambiguity ------------------------------------------------------------


def evaluate_ambiguity(
    rows: list[dict[str, Any]],
    threshold: float,
    tagger: Any = None,
) -> dict[str, Any]:
    """Precision and recall against the labelled ambiguous/clear set.

    Two modes, and the difference between them is the point.

    **Policy mode** (``tagger=None``) feeds the detector the *labelled* slots.
    It measures whether the decision rule is right, and it is close to
    tautological at low thresholds -- told which slots are missing, the
    detector reports ambiguity exactly when slots are missing. Reported
    because the threshold has to be tuned on something.

    **Pipeline mode** (``tagger`` supplied) runs the fine-tuned entity tagger
    over the raw utterance and derives the slots from what it actually found.
    This is the honest number: it includes the tagger's misses, which in
    deployment are most of why a clear request looks ambiguous.
    """
    tp = fp = tn = fn = 0
    signal_counts: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    for row in rows:
        if tagger is not None:
            spans = tagger.predict(row["text"]).spans
            entity_labels = [s.label for s in spans]
            unresolved_times = [
                s.text
                for s in spans
                if s.label == "DATE_TIME_EXPR" and not normalise(s.text, REFERENCE_NOW).resolved
            ]
            references = [s.text for s in spans if s.label == "REFERENCE_PRONOUN"]
        else:
            labelled_missing = list(row["missing_slots"])
            # Present-but-unresolvable times are modelled as a missing slot;
            # the labelled set records them as a missing DATE_TIME_EXPR.
            entity_labels = [
                slot
                for slot in ("TASK_REF", "TASK_TITLE", "DATE_TIME_EXPR", "DOCUMENT_REF")
                if slot not in labelled_missing
            ]
            unresolved_times = []
            references = ["it"] if row["unresolved_reference"] else []

        result = detect(
            intent=row["intent"],
            distribution={row["intent"]: 1.0},
            entity_labels=entity_labels,
            unresolved_references=references,
            unresolved_times=unresolved_times,
            threshold=threshold,
        )
        gold = bool(row["ambiguous"])
        if result.ambiguous and gold:
            tp += 1
            for reason in result.reasons:
                signal_counts[reason.split(":")[0]] += 1
        elif result.ambiguous and not gold:
            fp += 1
            if len(failures) < 10:
                failures.append(
                    {"text": row["text"], "kind": "false positive", "reasons": result.reasons}
                )
        elif not result.ambiguous and gold:
            fn += 1
            if len(failures) < 10:
                failures.append(
                    {"text": row["text"], "kind": "false negative", "reason": row["reason"]}
                )
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(rows),
        "mode": "pipeline" if tagger is not None else "policy",
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / len(rows), 4) if rows else 0.0,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "signals_when_correct": dict(signal_counts),
        "failures": failures,
    }


def sweep_threshold(rows: list[dict[str, Any]], tagger: Any = None) -> list[dict[str, float]]:
    """Precision/recall across thresholds, for tuning on validation."""
    out = []
    for threshold in (0.25, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.85):
        result = evaluate_ambiguity(rows, threshold, tagger)
        out.append(
            {
                "threshold": threshold,
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
            }
        )
    return out


# --- runner ---------------------------------------------------------------


async def main_async(args: argparse.Namespace) -> int:
    settings = Settings(_env_file=None)
    dialogues = load_jsonl(DATA / "multi_turn" / "test.jsonl")
    ambiguity_test = load_jsonl(DATA / "ambiguity" / "test.jsonl")
    ambiguity_val = load_jsonl(DATA / "ambiguity" / "val.jsonl")
    test_examples = read_jsonl(DATA / "single_turn" / "test.jsonl")

    resolvers: dict[str, Any] = {"rule": RuleResolver()}
    client = None
    if not args.skip_llm:
        try:
            client = LLMRegistry(settings).get(args.model)
            resolvers["llm_rewrite"] = LLMRewriteResolver(client)
        except Exception as exc:
            print(f"LLM rewrite skipped: {exc}")

    print(f"reference resolution ({len(dialogues)} dialogues)")
    references = await evaluate_references(dialogues, resolvers)
    for name, row in references.items():
        print(
            f"  {name:<12} antecedent {row['antecedent_recovered']:.3f}  "
            f"exact {row['exact_match']:.3f}  "
            f"no residual {row['no_residual_reference']:.3f}  "
            f"{row['ms_per_dialogue']:.1f} ms"
        )

    print("\ntemporal normalisation")
    temporal = evaluate_temporal(test_examples)
    print(
        f"  resolved {temporal['resolved']}/{temporal['expressions']} "
        f"({temporal['resolution_rate']:.3f})  {temporal['us_per_expression']:.0f} us/expression"
    )
    if temporal["unresolved"]:
        print(f"  unresolved: {temporal['unresolved']}")

    print(f"\nambiguity detection ({len(ambiguity_test)} test rows)")
    tagger = EntityTagger(Path(settings.nlp.artifacts_dir) / "entities")
    sweep = sweep_threshold(ambiguity_val, tagger if tagger.available else None)
    best = max(sweep, key=lambda r: r["f1"])
    threshold = settings.nlp.ambiguity_threshold

    ambiguity_policy = evaluate_ambiguity(ambiguity_test, threshold)
    print(
        f"  policy   P {ambiguity_policy['precision']:.3f}  "
        f"R {ambiguity_policy['recall']:.3f}  F1 {ambiguity_policy['f1']:.3f}"
        "   (gold slots -- measures the decision rule)"
    )
    ambiguity = ambiguity_policy
    if tagger.available:
        ambiguity_pipeline = evaluate_ambiguity(ambiguity_test, threshold, tagger)
        print(
            f"  pipeline P {ambiguity_pipeline['precision']:.3f}  "
            f"R {ambiguity_pipeline['recall']:.3f}  F1 {ambiguity_pipeline['f1']:.3f}"
            f"  {ambiguity_pipeline['confusion']}   (tagger output -- the honest number)"
        )
        ambiguity = ambiguity_pipeline
    else:
        print("  pipeline mode skipped: no entity artifact; run `make train-nlp`")
    print(f"  best threshold on validation: {best['threshold']:.2f} (F1 {best['f1']:.3f})")

    if client is not None:
        await client.aclose()

    payload = {
        "reference_resolution": references,
        "temporal": temporal,
        "ambiguity": ambiguity,
        "ambiguity_policy_mode": ambiguity_policy,
        "ambiguity_threshold_sweep_on_validation": sweep,
        "reference_now": REFERENCE_NOW.isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "nlp_layer.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "nlp_layer.md").write_text(render(payload), encoding="utf-8")
    print("\nresults -> eval/results/nlp_layer.{json,md}")
    return 0


def render(payload: dict[str, Any]) -> str:
    references = payload["reference_resolution"]
    temporal = payload["temporal"]
    ambiguity = payload["ambiguity"]

    lines = [
        "# NLP layer: references, temporal, ambiguity",
        "",
        "Produced by `make nlp-layer`. Every number is from a real run.",
        f"Reference time for temporal normalisation: `{payload['reference_now']}`.",
        "",
        "## Reference resolution",
        "",
        "| Resolver | Antecedent recovered | Exact match | No residual reference | Latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in references.items():
        lines.append(
            f"| {name} | {row['antecedent_recovered']:.3f} | {row['exact_match']:.3f} | "
            f"{row['no_residual_reference']:.3f} | {row['ms_per_dialogue']:.1f} ms |"
        )
    lines += [
        "",
        "**Antecedent recovered** is the metric that matters downstream: retrieval "
        "needs the right entity in the query, not the exact gold phrasing. "
        "**Exact match** is stricter than the system requires and is reported "
        "because it is the number a reader would otherwise assume.",
        "",
        "By reference kind:",
        "",
    ]
    for name, row in references.items():
        kinds = ", ".join(f"{k} {v}" for k, v in row["by_kind"].items())
        lines.append(f"- `{name}`: {kinds}")

    lines += [
        "",
        "## Temporal normalisation",
        "",
        f"- Expressions in the test split: **{temporal['expressions']}**",
        f"- Resolved to an absolute timestamp: **{temporal['resolved']}** "
        f"({temporal['resolution_rate']:.1%})",
        f"- Cost: **{temporal['us_per_expression']:.0f} microseconds** per expression",
        "",
        "This measures coverage, not correctness: exact timestamps are asserted by "
        "the table-driven tests in `backend/tests/test_temporal.py`, which pin 51 "
        "cases against a fixed reference time. Nothing here is computed by a model.",
        "",
    ]
    if temporal["unresolved"]:
        lines += ["Expressions that defeated it:", ""]
        for expression, count in temporal["unresolved"].items():
            lines.append(f"- `{expression}` ({count})")
        lines.append("")

    lines += [
        "## Ambiguity detection",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Threshold | {ambiguity['threshold']:.2f} |",
        f"| Precision | **{ambiguity['precision']:.3f}** |",
        f"| Recall | **{ambiguity['recall']:.3f}** |",
        f"| F1 | {ambiguity['f1']:.3f} |",
        f"| Accuracy | {ambiguity['accuracy']:.3f} |",
        "",
        f"Confusion: {ambiguity['confusion']} over {ambiguity['n']} test rows.",
        "",
        "### Threshold sweep (validation split)",
        "",
        "| Threshold | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in payload["ambiguity_threshold_sweep_on_validation"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} |"
        )
    lines += [
        "",
        "Tuned on validation only; the test split above is scored at the "
        "configured threshold, not at the sweep's best.",
        "",
    ]
    if ambiguity["failures"]:
        lines += ["### Where it is wrong", "", "| Utterance | Error |", "| --- | --- |"]
        for failure in ambiguity["failures"][:8]:
            lines.append(f"| {failure['text']} | {failure['kind']} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--model", default="ollama:qwen2.5:7b-instruct")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
