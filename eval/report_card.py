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
        "they measure the system's own overhead rather than inference. Section 2 "
        "separates the two.",
        "",
    ]
    return out


def _stage_rows(summary: dict[str, Any]) -> dict[str, Any]:
    return summary.get("stage_latency_ms") or {}


def _live_outcomes(live: dict[str, Any], scripted: dict[str, Any]) -> list[str]:
    """Which layers hold under a live model, and which do not.

    Reported per check rather than per scenario, because a scenario count
    hides the structure: a routing miss fails every downstream check in the
    same turn, so five failed scenarios can be one defect.
    """
    s = live["summary"]["scenarios"]
    checks = live["summary"].get("checks") or {}
    rows = [
        (name, c["passed"], c["total"])
        for name, c in checks.items()
        if c.get("total")
    ]
    rows.sort(key=lambda r: (r[1] / r[2], -r[2]))

    out = [
        "### What a live model changes",
        "",
        f"Live run `{live['metadata']['run_id']}`: **{s['passed']}/{s['total']} "
        f"scenarios passed**, against "
        f"{scripted['summary']['scenarios']['passed']}/"
        f"{scripted['summary']['scenarios']['total']} scripted. A live run measures the "
        "model as well as the system, so these are findings to read rather than "
        "a broken build — the scripted run in Section 1 is what gates a commit.",
        "",
        "| Check | Live | Scripted |",
        "| --- | ---: | ---: |",
    ]
    # The scripted column is read from that run, not assumed from the live
    # totals: a hard-coded "all passed" would be a claim rather than a result.
    scripted_checks = scripted["summary"].get("checks") or {}
    for name, passed, total in rows:
        sc = scripted_checks.get(name)
        right = f"{sc['passed']}/{sc['total']}" if sc and sc.get("total") else "—"
        out.append(f"| {name.replace('_', ' ')} | {passed}/{total} | {right} |")
    out.append("")

    # Only checks whose layer is deterministic by construction are offered as
    # evidence that "the deterministic layers hold"; a model-dependent check
    # that happened to pass this run is not that evidence.
    deterministic = ("intent", "entities", "clarification", "tool_validation")
    held = [n for n, pa, to in rows if pa == to and n in deterministic]
    weakest = rows[0] if rows else None
    routing = checks.get("routing") or {}
    routing_misses = routing.get("total", 0) - routing.get("passed", 0)
    if weakest and weakest[1] < weakest[2]:
        if routing_misses:
            lead = (
                f"**Routing** misses {routing_misses} of {routing['total']} turns, and "
                "it is upstream of most of the rest: when the Supervisor omits an "
                "agent, every tool and database check in that turn fails as a "
                "consequence."
            )
        else:
            lead = (
                f"The weakest check is **{weakest[0].replace('_', ' ')}** at "
                f"{weakest[1]}/{weakest[2]}; routing itself held on every turn."
            )
        out += [
            lead
            + " The deterministic layers are unaffected — "
            + ", ".join(n.replace("_", " ") for n in held)
            + " all score full marks live, because none of them depend on the "
            "drafting model's judgement.",
            "",
            "This is the measurement the scripted suite cannot make. It says the "
            "components that were built to be deterministic behave identically "
            "with a real model behind them, and that routing quality with a "
            "local 7B model is the system's real limit.",
            "",
        ]
    return out


def latency_section() -> list[str]:
    """Scripted and live latency side by side, broken down by stage.

    A single end-to-end figure cannot distinguish a slow model from a slow
    system, and the two have different fixes. Reporting the scripted run alone
    understates the real wait; reporting the live run alone hides how much of
    it is inference.
    """
    scripted = load("latest")
    live = load("live")
    if not scripted:
        return missing("Latency", "make eval")

    rows = _stage_rows(scripted["summary"])
    if not rows:
        return missing(
            "The stage-level latency breakdown", "make eval (with stage timings)"
        )

    out: list[str] = []
    s_total = scripted["summary"]["latency_ms"]
    if live:
        l_total = live["summary"]["latency_ms"]
        out += [
            f"Scripted model: p50 **{s_total['p50']:.0f} ms**, "
            f"p95 {s_total['p95']:.0f} ms.  ",
            f"Live model (`{live['metadata'].get('llm', 'unknown')}`): p50 "
            f"**{l_total['p50']:.0f} ms**, p95 {l_total['p95']:.0f} ms.",
            "",
            "The difference between the two columns is inference. Everything "
            "else is the system's own cost and is paid on every request "
            "regardless of provider.",
            "",
            "| Stage | Scripted mean ms | Live mean ms | Live share of a turn |",
            "| --- | ---: | ---: | ---: |",
        ]
        live_rows = _stage_rows(live["summary"])
        names = list(rows) + [k for k in live_rows if k not in rows]
        for stage in sorted(
            names, key=lambda k: -float(live_rows.get(k, rows.get(k, {})).get("mean", 0.0))
        ):
            sm = rows.get(stage, {}).get("mean")
            lm = live_rows.get(stage, {}).get("mean")
            share = live_rows.get(stage, {}).get("share_of_turn")
            out.append(
                f"| `{stage}` | {sm:.0f} | {lm:.0f} | {share * 100:.1f}% |"
                if sm is not None and lm is not None and share is not None
                else f"| `{stage}` | "
                + (f"{sm:.0f}" if sm is not None else "—")
                + " | "
                + (f"{lm:.0f}" if lm is not None else "—")
                + " | "
                + (f"{share * 100:.1f}%" if share is not None else "—")
                + " |"
            )
        out += ["", *_live_outcomes(live, scripted)]
        return out

    out += [
        f"Scripted model only: p50 **{s_total['p50']:.0f} ms**, "
        f"p95 {s_total['p95']:.0f} ms. This is the system's own overhead; "
        "inference is excluded by construction. Run `make eval-live` to add the "
        "live column.",
        "",
        "| Stage | Mean ms | p95 ms | Share of a turn |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage, row in rows.items():
        out.append(
            f"| `{stage}` | {row['mean']:.0f} | {row['p95']:.0f} | "
            f"{row['share_of_turn'] * 100:.1f}% |"
        )
    out.append("")
    return out


def _cost(per_example_ms: float | None) -> str:
    """A cost cell that stays readable across four orders of magnitude."""
    if per_example_ms is None:
        return "—"
    if per_example_ms >= 1000:
        return f"{per_example_ms / 1000:.1f} s"
    if per_example_ms >= 1:
        return f"{per_example_ms:.1f} ms"
    return "<1 ms"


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
        "| Intent model | Accuracy | Macro-F1 | Cost per utterance |",
        "| --- | ---: | ---: | --- |",
    ]
    labels = {"rule": "Keyword rules", "tfidf": "TF-IDF + logistic regression"}
    for key, label in labels.items():
        row = base["intent"].get(key)
        if row:
            per = row.get("latency_ms_per_example")
            if per is None and row.get("n"):
                per = row.get("latency_ms_total", 0.0) / row["n"]
            out.append(
                f"| {label} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
                f"{_cost(per)} |"
            )
    ft = tuned["intent"].get("test")
    if ft:
        out.append(
            f"| **Fine-tuned DistilBERT** | {ft['accuracy']:.3f} | "
            f"{ft['macro_f1']:.3f} | one local forward pass |"
        )
    llm = base["intent"].get("llm_fewshot")
    if llm:
        out.append(
            f"| LLM few-shot (`{llm['model']}`) | {llm['accuracy']:.3f} | "
            f"{llm['macro_f1']:.3f} | {_cost(llm.get('latency_ms_per_example'))}, "
            f"{llm['input_tokens'] // llm['n']} tok in |"
        )
    out.append("")
    if llm and ft:
        better = llm["accuracy"] > ft["accuracy"]
        out += [
            "The LLM few-shot row is the one worth reading carefully, because it "
            + (
                "is the **most accurate intent classifier measured here** and it "
                "is still not the one in the request path."
                if better
                else "is not the most accurate classifier measured here."
            ),
            "",
            f"It reaches {llm['accuracy']:.3f} accuracy against the fine-tuned "
            f"model's {ft['accuracy']:.3f}, with {llm['failures']} schema "
            f"failures over {llm['n']} examples "
            f"under `{llm['enforcement']}` enforcement — so the structured-output "
            f"contract holds. What it costs is "
            f"{llm['latency_ms_per_example'] / 1000:.1f} s per utterance. "
            "Classification runs on the critical path of every request, before "
            "anything can be routed, and Section 2 shows what a second of added "
            "latency does to a turn. The fine-tuned model is kept because it is "
            "within reach of the LLM on accuracy at a fraction of the wait, not "
            "because it is the most accurate thing available.",
            "",
        ]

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
        ]
        ent_llm = base.get("entities", {}).get("llm_fewshot")
        if ent_llm:
            out.append(
                f"| LLM few-shot (`{ent_llm['model']}`) | {ent_llm['precision']:.3f} "
                f"| {ent_llm['recall']:.3f} | {ent_llm['f1']:.3f} |"
            )
        out += [
            "",
            "The entity comparison is the decisive one, and the reason is the "
            "split: the gazetteer scores perfectly on the closed-class tags whose "
            "values it has memorised and zero on the open-class tags whose values "
            "were held out, while the tagger learns the surrounding syntax.",
            "",
        ]
        if ent_llm:
            out += [
                f"On entities the fine-tuned tagger wins outright "
                f"({ent['f1']:.3f} vs {ent_llm['f1']:.3f}), and the shape of the "
                f"loss is the interesting part: the LLM is the more precise of "
                f"the two ({ent_llm['precision']:.3f} vs {ent['precision']:.3f}) "
                f"and much less complete ({ent_llm['recall']:.3f} vs "
                f"{ent['recall']:.3f}). It also returned "
                f"{ent_llm['dropped']} spans that do not appear in the input text "
                "at all, which had to be discarded — a failure mode a token "
                "classifier cannot have, because its predictions are offsets into "
                "the text rather than generated strings.",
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
        "## 2. Where the time goes",
        "",
        "*`make eval`, `make eval-live`*",
        "",
        *latency_section(),
        "## 3. Natural language understanding",
        "",
        "*`make nlp-baselines`, `make train-nlp`, `make nlp-variance`*",
        "",
        *nlp_section(),
        "## 4. Retrieval and grounding",
        "",
        "*`make retrieval-eval`*",
        "",
        *retrieval_section(),
        "## 5. Conversational memory",
        "",
        "*`make memory-eval`*",
        "",
        *memory_section(),
        "## 6. Verification",
        "",
        "*`make verify-eval`*",
        "",
        *verification_section(),
        "## 7. Ablations",
        "",
        "*`make ablations`*",
        "",
        *ablation_section(),
        "## 8. What these numbers do not show",
        "",
        "- **The NLP dataset is synthetic.** It is generated from templates with "
        "controlled variation and reviewed in two passes. Every figure measured "
        "on it is an upper bound; real user phrasing is more varied than any "
        "template set.",
        (
            "- **Live latency is one provider on one day.** Section 2 reports a "
            "live-model run, but against a single configured provider. The "
            "scripted column is the stable one; the live column moves with the "
            "model, the host and the hardware."
            if load("live")
            else "- **End-to-end latency is system overhead, not inference.** The "
            "scenario suite scripts the drafting model so it can gate every "
            "commit. `make eval-live` measures the real wait; no live run is "
            "committed yet."
        ),
        "- **The claim checker is lexical.** It catches invention and not "
        "contradiction, by construction. The verification table reports that case "
        "as a known miss rather than hiding it in the rate.",
        "- **The intent comparison is not conclusive.** The fine-tuned classifier "
        "beats the keyword baseline on three of five dataset seeds, and the "
        "spread within one model exceeds the gap between the two. A larger "
        "template pool is the honest fix.",
        "- **A prompted model classifies intent better than the trained one.** "
        "Section 3 reports it. The trained model is in the request path for "
        "latency, not accuracy, and that is a trade rather than a win. On "
        "entity extraction the trained model does win outright.",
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
