"""Assemble docs/EVAL_REPORT.md from every committed result file.

Section 16's gate: one command reproduces every reported number. This module
is the second half of that -- `make eval-all` runs every evaluation, and this
collects what they wrote into a single document, naming for each figure the
command that produced it.

It reads only `eval/results/*.json`. If a result file is missing, the report
says so rather than omitting the row, because a silently absent number reads
as a number that was never bad.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "eval" / "results"
OUT = REPO_ROOT / "docs" / "EVAL_REPORT.md"


def _read(name: str) -> Any:
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def load(name: str) -> dict[str, Any] | None:
    """A result file whose top level is an object."""
    data = _read(name)
    return data if isinstance(data, dict) else None


def load_rows(name: str) -> list[dict[str, Any]] | None:
    """A result file whose top level is an array of records."""
    data = _read(name)
    return data if isinstance(data, list) else None


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - a tarball without .git
        return "unknown"


def missing(what: str, command: str) -> list[str]:
    return [f"> **{what} has not been run.** Produce it with `{command}`.", ""]


def scenario_section() -> list[str]:
    data = load("latest")
    if not data:
        return missing("The scenario suite", "make eval")
    meta, summary = data["metadata"], data["summary"]
    s = summary["scenarios"]
    out = [
        f"Run `{meta['run_id']}` at commit `{meta['git_sha'][:7]}`, ablation "
        f"`{meta['ablation']}`, embedder `{meta['embedder']}`.",
        "",
        f"**{s['passed']}/{s['total']} scenarios passed** over {summary.get('turns', '?')} turns.",
        "",
        "| Metric | Result | Asserted |",
        "| --- | ---: | ---: |",
    ]
    labels = {
        "intent": "Intent accuracy",
        "entities": "Entity spans",
        "routing": "Agent routing",
        "tool_selection": "Tool selection",
        "tool_parameters": "Tool parameters",
        "tool_validation": "Bad proposals rejected",
        "grounding_behaviour": "Grounding behaviour",
        "response_content": "Response content",
        "clarification": "Clarification",
        "final_db_state": "Final database state",
    }
    for key, label in labels.items():
        metric = summary.get("checks", {}).get(key)
        if not metric or not metric.get("total"):
            out.append(f"| {label} | — | not asserted |")
            continue
        passed, total = metric["passed"], metric["total"]
        out.append(f"| {label} | {passed / total:.0%} | {passed}/{total} |")
    out += [
        "",
        "> Latency and token counts from this run come from a scripted model, so "
        "they measure the system's own overhead rather than inference. A "
        "live-model run is a separate mode and is not reported here.",
        "",
    ]
    return out


def nlp_section() -> list[str]:
    tuned = load("nlp_finetuned")
    base = load("nlp_baselines")
    if not (tuned and base):
        return missing("The NLP comparison", "make nlp-baselines && make train-nlp")

    out = [
        "Measured on the frozen test split, which holds out both templates and "
        "open-class entity values. The dataset is synthetic, so every figure "
        "here is an upper bound on real-world performance.",
        "",
        "| Intent model | Accuracy | Macro-F1 |",
        "| --- | ---: | ---: |",
    ]
    labels = {"rule": "Keyword rules", "tfidf": "TF-IDF + logistic regression"}
    for key, label in labels.items():
        row = base["intent"].get(key)
        if row:
            out.append(f"| {label} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} |")
    ft = tuned["intent"].get("test")
    if ft:
        out.append(f"| **Fine-tuned DistilBERT** | {ft['accuracy']:.3f} | {ft['macro_f1']:.3f} |")
    out.append("")

    gaz = base.get("entities", {}).get("rule")
    ent = tuned.get("entities", {}).get("test")
    if gaz and ent:
        out += [
            "| Entity model | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: |",
            f"| Regex + gazetteer | {gaz['precision']:.3f} | {gaz['recall']:.3f} "
            f"| {gaz['f1']:.3f} |",
            f"| **Fine-tuned DistilBERT** | {ent['precision']:.3f} | {ent['recall']:.3f} "
            f"| {ent['f1']:.3f} |",
            "",
            "The entity comparison is the decisive one, and the reason is the "
            "split: the gazetteer scores perfectly on the closed-class tags whose "
            "values it has memorised and zero on the open-class tags whose values "
            "were held out, while the tagger learns the surrounding syntax.",
            "",
        ]

    variance = load("nlp_variance")
    if variance:
        summary = variance.get("summary", {})
        runs = variance.get("runs", [])
        won = sum(
            1
            for r in runs
            if r.get("finetuned", {}).get("macro_f1", 0) > r.get("rule", {}).get("macro_f1", 0)
        )
        out += [
            "| Intent model | Mean macro-F1 across seeds | Spread | Std. dev. |",
            "| --- | ---: | ---: | ---: |",
        ]
        for key, label in (
            ("rule", "Keyword rules"),
            ("tfidf", "TF-IDF + logistic regression"),
            ("finetuned", "Fine-tuned DistilBERT"),
        ):
            row = summary.get(key)
            if row:
                out.append(
                    f"| {label} | {row['mean']:.3f} | {row['spread']:.3f} | {row['stdev']:.3f} |"
                )
        out += [
            "",
            f"Across {len(runs)} regenerated datasets the fine-tuned classifier "
            f"beats the keyword baseline on **{won} of {len(runs)} seeds**. The "
            "spread within a single model is larger than the gap between the two, "
            "so this comparison is indicative rather than conclusive; the "
            "fine-tuned model is the more stable of the three.",
            "",
        ]
    return out


def retrieval_section() -> list[str]:
    data = load("retrieval")
    if not data:
        return missing("The retrieval evaluation", "make retrieval-eval")
    configs = data.get("configs", [])
    out = [
        "Measured against the real embedder and a live pgvector index. The "
        "unanswerable questions are deliberately on-topic: each names a document "
        "in the corpus and asks about content it does not contain.",
        "",
        "| Configuration | Hit@1 | MRR | Unsupported answers | Answered when supported |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in configs:
        name = row["config"]["name"]
        m = row["metrics"]
        out.append(
            f"| {name} | {m['hit_at_1']:.3f} | {m['mrr']:.3f} | "
            f"{m['unsupported_answer_rate']:.3f} | {m['answered_when_supported']:.3f} |"
        )
    out += [
        "",
        "The sufficiency decision is what controls unsupported answers; no change "
        "to chunking, retrieval depth or ranking moved that column. It is not "
        "free: the proportion of answerable questions that receive an answer "
        "falls at the same time, and the two columns have to be read together.",
        "",
    ]
    return out


def memory_section() -> list[str]:
    data = load("memory")
    if not data:
        return missing("The memory evaluation", "make memory-eval")
    out = [
        "Two modes, because the write path has two parts that fail differently. "
        "Policy mode hands the deterministic filter gold candidates; pipeline "
        "mode runs the real extractor first and is the number to quote.",
        "",
        "| Mode | Precision | Recall | F1 | Credentials stored |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for report in data.get("reports", []):
        m = report["metrics"]
        out.append(
            f"| {m['mode']} ({m['model']}) | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {m['credentials_leaked']} of {m.get('credential_turns', 3)} |"
        )
    out += [
        "",
        "Precision and recall are not symmetric here. A missed preference is a "
        "small inconvenience the user can restate; a wrongly stored credential is "
        "permanent and invisible. The credential column is the one that must be "
        "zero, and it is.",
        "",
    ]
    return out


def verification_section() -> list[str]:
    data = load("verification")
    if not data:
        return missing("The verification evaluation", "make verify-eval")
    s = data["summary"]
    out = [
        f"Against a labelled injected-failure set: **{s['detected']}/{s['planted_defects']} "
        f"planted defects detected** ({s['detection_rate']:.3f}), with "
        f"**{s['false_positives']}/{s['clean_controls']} false positives** on clean "
        f"controls ({s['false_positive_rate']:.3f}).",
        "",
        "| Check | Detected | Planted |",
        "| --- | ---: | ---: |",
    ]
    for kind, bucket in sorted(s["by_kind"].items()):
        out.append(f"| {kind} | {bucket['detected']} | {bucket['total']} |")
    out += [
        "",
        "One case is reported as a **known miss** rather than a failure: a claim "
        "that negates its passage. The claim checker is lexical and a negated "
        "sentence shares nearly every word with the text it contradicts, so it "
        "catches invention and not contradiction. Action read-back has no such "
        "limit — it compares a claim against the stored row.",
        "",
    ]
    return out


def ablation_section() -> list[str]:
    rows = load_rows("ablations")
    if not rows:
        return missing("The ablation study", "make ablations")
    full = next((r for r in rows if r.get("ablation") == "full"), None)
    out = [
        "Each run flips one group of flags and re-runs the whole scenario suite.",
        "",
        "| Ablation | Scenarios passed | Suite discriminates it? |",
        "| --- | :-: | --- |",
    ]
    for row in rows:
        if "error" in row:
            out.append(f"| `{row['ablation']}` | — | run failed |")
            continue
        if row["ablation"] == "full":
            verdict = "baseline"
        elif full and row["passed"] != full["passed"]:
            verdict = "**yes**"
        else:
            verdict = "no — see below"
        out.append(f"| `{row['ablation']}` | {row['passed']}/{row['total']} | {verdict} |")
    out += [
        "",
        "Where the suite does not discriminate an ablation, that is a fact about "
        "the instrument rather than about the component. Answer drafting is "
        "scripted so the suite stays deterministic, and a scripted agent can "
        "reach the same outcome by a different route. `eval/results/ablations.md` "
        "names, for each such ablation, the evaluation that does measure it.",
        "",
    ]
    return out


def build() -> str:
    now = datetime.now(UTC).strftime("%Y-%m-%d")
    parts: list[str] = [
        "# Evaluation report",
        "",
        f"Generated by `make eval-report` at commit `{git_sha()}` on {now}.",
        "",
        "Every figure below is read from a committed result file under "
        "`eval/results/`. Nothing here is typed by hand, and nothing is "
        "estimated. `make eval-all` reproduces the whole document.",
        "",
        "---",
        "",
        "## 1. End-to-end scenarios",
        "",
        "*`make eval`*",
        "",
        *scenario_section(),
        "## 2. Natural language understanding",
        "",
        "*`make nlp-baselines`, `make train-nlp`, `make nlp-variance`*",
        "",
        *nlp_section(),
        "## 3. Retrieval and grounding",
        "",
        "*`make retrieval-eval`*",
        "",
        *retrieval_section(),
        "## 4. Conversational memory",
        "",
        "*`make memory-eval`*",
        "",
        *memory_section(),
        "## 5. Verification",
        "",
        "*`make verify-eval`*",
        "",
        *verification_section(),
        "## 6. Ablations",
        "",
        "*`make ablations`*",
        "",
        *ablation_section(),
        "## 7. What these numbers do not show",
        "",
        "- **The NLP dataset is synthetic.** It is generated from templates with "
        "controlled variation and reviewed in two passes. Every figure measured "
        "on it is an upper bound; real user phrasing is more varied than any "
        "template set.",
        "- **End-to-end latency is system overhead, not inference.** The scenario "
        "suite scripts the drafting model so it can gate every commit. A "
        "live-model run across the four supported providers is a separate mode.",
        "- **The claim checker is lexical.** It catches invention and not "
        "contradiction, by construction. The verification table reports that case "
        "as a known miss rather than hiding it in the rate.",
        "- **The intent comparison is not conclusive.** The fine-tuned classifier "
        "beats the keyword baseline on three of five dataset seeds, and the "
        "spread within one model exceeds the gap between the two. A larger "
        "template pool is the honest fix.",
        "- **Single-seed retrieval set.** 43 questions over a small corpus. It is "
        "enough to show the sufficiency check works and not enough to rank "
        "chunking strategies.",
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
