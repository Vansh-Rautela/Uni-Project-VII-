"""Run the scenario suite under each ablation (Section 12).

What this can and cannot show is the point of the module. Flipping a flag and
re-running the suite answers one question: *does the suite notice?* Where it
does not, that is itself a result, and it has two very different causes which
this report keeps apart:

* **The component did not matter for these scenarios.** A real, if narrow,
  finding about the suite's coverage.
* **The harness cannot see the component.** Answer drafting is a scripted
  FakeLLM so the suite is deterministic, and a scripted agent can produce the
  same outcome by a different route. The retrieval threshold is the clearest
  case: disable it and the Knowledge agent is called where it would have been
  skipped, but with no scripted answer it still declines -- for the wrong
  reason. The honest measurement of that ablation lives in
  ``make retrieval-eval``, which runs a real corpus and reports the
  unsupported-answer rate directly.

Reporting "9/9 under every ablation" without that distinction would read as
evidence that none of these components matter, which is not what was measured.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "eval" / "results"

#: Where an ablation's real measurement lives, when the scenario suite is not
#: the right instrument for it.
MEASURED_ELSEWHERE: dict[str, str] = {
    "no_retrieval_threshold": (
        "`make retrieval-eval` — unsupported-answer rate on a real corpus "
        "(1.000 without the sufficiency check, 0.000 with it)"
    ),
    "no_long_term_memory": ("`make memory-eval` — write precision, recall and credentials stored"),
    "rule_intent": (
        "`make nlp-baselines` and `make nlp-variance` — intent accuracy and "
        "macro-F1 against the fine-tuned model across five dataset seeds"
    ),
    "no_short_term_context": (
        "`make nlp-layer` — reference resolution on the labelled multi-turn set "
        "(antecedent recovered 0.944)"
    ),
    "no_verification": (
        "`make verify-eval` — detection rate against a labelled injected-failure "
        "set, with the false-positive rate on clean controls"
    ),
}

METRIC_KEYS = (
    "intent",
    "routing",
    "tool_selection",
    "tool_parameters",
    "grounding_behaviour",
    "response_content",
    "clarification",
    "final_db_state",
)


def run_one(name: str) -> dict[str, Any]:
    stem = f"ablation_{name}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.runner",
            "--all",
            "--ablation",
            name,
            "--out",
            stem,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": f"{REPO_ROOT / 'backend'}:{REPO_ROOT}"},
    )
    path = RESULTS / f"{stem}.json"
    if not path.exists():
        return {"ablation": name, "error": proc.stderr.strip()[-400:] or "no results written"}
    payload = json.loads(path.read_text())
    scenarios = payload["summary"]["scenarios"]
    metrics = payload["summary"].get("checks", {})
    return {
        "ablation": name,
        "passed": scenarios["passed"],
        "total": scenarios["total"],
        "failed_ids": [s["scenario_id"] for s in payload["scenarios"] if not s["passed"]],
        "metrics": {key: metrics.get(key, {}) for key in METRIC_KEYS if key in metrics},
        "diff": payload["metadata"]["ablation_diff"],
    }


def render(rows: list[dict[str, Any]]) -> str:
    full = next((r for r in rows if r["ablation"] == "full"), None)
    out = [
        "# Ablation study",
        "",
        "Produced by `make ablations`. Each run flips one group of flags and "
        "re-runs the whole scenario suite; the diff shown is the complete "
        "description of what changed.",
        "",
        "## Results",
        "",
        "| Ablation | Scenarios passed | Scenarios that failed | Flags changed |",
        "| --- | :-: | --- | --- |",
    ]
    for row in rows:
        if "error" in row:
            out.append(f"| `{row['ablation']}` | — | run failed | {row['error'][:60]} |")
            continue
        failed = ", ".join(row["failed_ids"]) or "—"
        diff = ", ".join(f"{k}={v}" for k, v in sorted(row["diff"].items())) or "none (full system)"
        out.append(f"| `{row['ablation']}` | {row['passed']}/{row['total']} | {failed} | {diff} |")

    out += ["", "## Reading this table", ""]
    insensitive = [
        r
        for r in rows
        if "error" not in r and full and r["ablation"] != "full" and r["passed"] == full["passed"]
    ]
    if insensitive:
        out += [
            "The suite did **not** discriminate these ablations:",
            "",
        ]
        for row in insensitive:
            note = MEASURED_ELSEWHERE.get(row["ablation"])
            where = f" Measured instead by {note}." if note else ""
            out.append(f"- `{row['ablation']}` — same pass count as the full system.{where}")
        out += [
            "",
            "That is not evidence the components do not matter. Answer drafting "
            "uses a scripted model so the suite stays deterministic, and a "
            "scripted agent can reach the same outcome by a different route. "
            "Disabling the retrieval threshold, for instance, makes the "
            "Knowledge agent run where it would have been skipped — and with "
            "no scripted answer it still declines, for the wrong reason. The "
            "ablations whose real instrument is elsewhere are named above.",
            "",
        ]
    sensitive = [
        r
        for r in rows
        if "error" not in r and full and r["ablation"] != "full" and r["passed"] != full["passed"]
    ]
    if sensitive:
        out += ["The suite **did** discriminate these:", ""]
        for row in sensitive:
            out.append(
                f"- `{row['ablation']}` — {row['passed']}/{row['total']} "
                f"(failed: {', '.join(row['failed_ids'])})"
            )
        out.append("")
    else:
        out += [
            "No ablation changed the pass count. The suite's scenarios are "
            "chosen to pin behaviour that must not regress, not to be fragile "
            "under configuration change, so this is unsurprising — but it does "
            "mean the suite is not the instrument for the ablation table, and "
            "the component-level evaluations named above are.",
            "",
        ]
    return "\n".join(out)


async def main_async(args: argparse.Namespace) -> int:
    from eval.runner import ABLATIONS

    if args.render_only:
        rows = json.loads((RESULTS / "ablations.json").read_text())
        (RESULTS / "ablations.md").write_text(render(rows), encoding="utf-8")
        print("re-rendered eval/results/ablations.md from the saved run")
        return 0

    names = args.only or list(ABLATIONS)
    rows = []
    for name in names:
        print(f"--- {name}")
        row = run_one(name)
        rows.append(row)
        if "error" in row:
            print(f"    failed: {row['error'][:120]}")
        else:
            print(f"    {row['passed']}/{row['total']} scenarios")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ablations.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (RESULTS / "ablations.md").write_text(render(rows), encoding="utf-8")
    print("\nresults -> eval/results/ablations.json, eval/results/ablations.md")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="ablation names to run")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="re-render the report from the last run without re-running it",
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
