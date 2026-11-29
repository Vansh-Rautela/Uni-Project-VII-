"""Write the evaluation results as JSON and Markdown.

Lifecycle role: the artefact every number in the final report is quoted from.

Two rules the writer enforces:

* **Denominators are always shown.** "100%" over four turns is not the same
  claim as "100%" over four hundred, and a reader must be able to tell.
* **Unbuilt subsystems are named, not hidden.** A metric whose subsystem does
  not exist yet prints as ``n/a`` with the phase that will build it.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.metrics import ScenarioRecord, rate_for

#: Section 12's metric table, mapped onto the checks that currently exist.
METRIC_ROWS: list[tuple[str, str, str]] = [
    ("NLP — intent", "intent", "Intent accuracy against the labelled expectation"),
    ("NLP — entities", "entities", "Entity-level F1"),
    ("Agent routing", "routing", "Correct agent chosen for the turn"),
    ("Tool selection", "tool_selection", "Correct tools called, in order"),
    ("Tool parameters", "tool_parameters", "Correct arguments passed to each tool"),
    ("Tool validation", "tool_validation", "Bad proposals rejected by the validator"),
    ("Grounding behaviour", "grounding_behaviour", "Answered with citations, or declined"),
    ("Response content", "response_content", "Required content present, forbidden absent"),
    ("Clarification", "clarification", "Ambiguous input produced a question"),
    ("Workflow success", "final_db_state", "Final database state matches"),
]


def write_reports(
    directory: Path,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    records: list[ScenarioRecord],
    stem: str = "latest",
) -> tuple[Path, Path]:
    payload = {
        "metadata": metadata,
        "summary": summary,
        "scenarios": [
            {
                **asdict(record),
                "passed": record.passed,
            }
            for record in records
        ],
    }
    json_path = directory / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if stem == "latest":
        (directory / f"{metadata['run_id']}.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )

    md_path = directory / f"{stem}.md"
    md_path.write_text(render_markdown(metadata, summary, records), encoding="utf-8")
    return json_path, md_path


def _stage_table(summary: dict[str, Any]) -> list[str]:
    """Per-stage latency, so a slow turn can be attributed to a stage.

    Omitted rather than rendered empty when a run predates stage timings, so
    an older results file still renders.
    """
    stages = summary.get("stage_latency_ms") or {}
    if not stages:
        return []
    lines = [
        "### Where the time goes",
        "",
        "| Stage | Mean ms | p95 ms | Share of a turn | Turns present |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for stage, row in stages.items():
        lines.append(
            f"| `{stage}` | {row['mean']:.0f} | {row['p95']:.0f} | "
            f"{row['share_of_turn'] * 100:.1f}% | {row['turns_present']} |"
        )
    lines += [
        "",
        "Shares are averaged over every turn, not only the turns a stage ran "
        "in, so they are comparable across stages and sum to the turn.",
        "",
    ]
    return lines


def render_markdown(
    metadata: dict[str, Any], summary: dict[str, Any], records: list[ScenarioRecord]
) -> str:
    scenarios = summary["scenarios"]
    lines: list[str] = [
        "# Evaluation report",
        "",
        f"**Run** `{metadata['run_id']}`  ",
        f"**Phase** {metadata['phase']}  ",
        f"**Mode** {metadata['mode']}  ",
        f"**Commit** `{metadata.get('git_sha') or 'unknown'}`  ",
        f"**Embedder** `{metadata['embedder']}`  ",
        f"**Ablation** {metadata['ablation']}"
        + (f" (diff: `{metadata['ablation_diff']}`)" if metadata["ablation_diff"] else ""),
        "",
        "Every number below comes from this run. Nothing is estimated.",
        "",
        "## Summary",
        "",
        f"- Scenarios: **{scenarios['passed']}/{scenarios['total']} passed**"
        + (f", {scenarios['errored']} errored" if scenarios["errored"] else ""),
        f"- Turns: {summary['turns']}",
        f"- Latency: p50 {summary['latency_ms']['p50']} ms, p95 {summary['latency_ms']['p95']} ms",
        f"- Tokens: {summary['tokens']['input']} in, {summary['tokens']['output']} out",
        "",
        (
            "> Every model call in this run went to a live provider, so the "
            "latency below is real inference. Scenario outcomes under a live "
            "model measure the model as well as the system; the scripted run "
            "is what gates a commit."
            if metadata.get("live")
            else "> Latency and token counts are from `FakeLLM`, so they measure "
            "the system's own overhead, not model inference. Live-model numbers "
            "come from `make eval-live`."
        ),
        "",
        *_stage_table(summary),
        "## Metrics",
        "",
        "| Metric | Result | What it measures |",
        "| --- | --- | --- |",
    ]

    for label, check_name, description in METRIC_ROWS:
        rate = rate_for(records, check_name)
        if rate.total == 0 and rate.not_applicable == 0:
            result = "— not asserted by any scenario"
        elif rate.total == 0:
            result = f"**n/a** — not built yet ({rate.not_applicable} assertion(s) waiting)"
        else:
            result = rate.render()
        lines.append(f"| {label} | {result} | {description} |")

    lines += ["", "## Scenarios", ""]
    for record in records:
        status = "PASS" if record.passed else "FAIL"
        tags = f" `{'` `'.join(record.tags)}`" if record.tags else ""
        lines += [
            f"### {status} — {record.scenario_id}{tags}",
            "",
            record.description,
            "",
        ]
        if record.error:
            lines += [f"**Error:** {record.error}", ""]
        for turn in record.turns:
            lines += [
                f"**Turn {turn.turn_index + 1}** — {turn.user}",
                "",
                f"> {turn.response.replace(chr(10), ' ')[:300]}",
                "",
            ]
            for check in turn.checks:
                mark = {"pass": "ok", "fail": "FAIL", "n/a": "n/a"}[check.outcome]
                detail = f" — {check.detail}" if check.detail else ""
                lines.append(f"- `{mark}` {check.name}{detail}")
            lines.append("")
        if record.db_checks:
            lines += ["**Final database state**", ""]
            for check in record.db_checks:
                mark = {"pass": "ok", "fail": "FAIL", "n/a": "n/a"}[check.outcome]
                detail = f" — {check.detail}" if check.detail else ""
                lines.append(f"- `{mark}` {check.name}{detail}")
            lines.append("")

    na_names = sorted({c.name for r in records for c in r.all_checks if c.outcome == "n/a"})
    if na_names:
        lines += [
            "## Not yet measurable",
            "",
            "These scenarios assert behaviour whose subsystem is not built. The "
            "assertions are kept so the scenario files accumulate rather than "
            "being rewritten each phase.",
            "",
        ]
        for name in na_names:
            example = next(
                c for r in records for c in r.all_checks if c.name == name and c.outcome == "n/a"
            )
            lines.append(f"- **{name}** — {example.detail}")
        lines.append("")
    return "\n".join(lines)
