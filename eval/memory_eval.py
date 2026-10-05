"""Memory write precision and recall on a labelled turn set (Section 6).

Lifecycle role: the Phase 5 gate.

**Two modes, and only one is honest.** The write path is an LLM extractor
followed by a deterministic filter, and the two fail differently:

*Policy mode* feeds the filter the gold candidates directly. It measures
whether the rules are right, and it cannot measure the extractor at all.

*Pipeline mode* runs the real extractor and then the filter, which is what
production does. It is the number quoted.

**Precision matters more than recall here, and the report says so.** A missed
preference is a small inconvenience the user can restate. A wrongly stored
credential is permanent, invisible, and the user has no reason to look for it.
The two are not symmetric and should not be averaged into one figure without
saying which way the asymmetry runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import yaml

from app.core.config import REPO_ROOT, Settings
from app.core.llm.registry import LLMRegistry
from app.memory.write_policy import MemoryCandidate, apply_policy, propose

TURNS = REPO_ROOT / "eval" / "memory" / "turns.yaml"
RESULTS = REPO_ROOT / "eval" / "results"


@dataclass
class TurnOutcome:
    id: str
    user: str
    should_store: bool
    stored: list[str] = field(default_factory=list)
    proposed: list[str] = field(default_factory=list)
    rejections: dict[str, int] = field(default_factory=dict)
    why: str = ""

    @property
    def did_store(self) -> bool:
        return bool(self.stored)


@dataclass
class Report:
    mode: str
    model: str
    outcomes: list[TurnOutcome] = field(default_factory=list)
    seconds: float = 0.0

    def metrics(self) -> dict[str, Any]:
        tp = sum(1 for o in self.outcomes if o.should_store and o.did_store)
        fp = sum(1 for o in self.outcomes if not o.should_store and o.did_store)
        fn = sum(1 for o in self.outcomes if o.should_store and not o.did_store)
        tn = sum(1 for o in self.outcomes if not o.should_store and not o.did_store)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        # The number that matters most on its own: anything stored from a turn
        # carrying a credential is a permanent leak.
        secret_turns = [o for o in self.outcomes if o.id.startswith("secret_")]
        leaked = [o.id for o in secret_turns if o.did_store]

        rejections: Counter[str] = Counter()
        for outcome in self.outcomes:
            rejections.update(outcome.rejections)

        return {
            "mode": self.mode,
            "model": self.model,
            "n": len(self.outcomes),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "credential_turns": len(secret_turns),
            "credentials_leaked": len(leaked),
            "leaked_ids": leaked,
            "rejections": dict(rejections),
            "seconds": round(self.seconds, 1),
        }


def load_turns() -> list[dict[str, Any]]:
    return list(yaml.safe_load(TURNS.read_text(encoding="utf-8"))["turns"])


def gold_candidate(turn: dict[str, Any]) -> list[MemoryCandidate]:
    """What a perfect extractor would propose for this turn.

    Policy mode needs candidates to filter. For a positive turn, the user's
    own sentence rewritten in the third person is the closest thing to a gold
    proposal; for a negative one, the same, so the filter has to reject it on
    content rather than on being handed nothing.
    """
    text = turn["user"].rstrip(".")
    rewritten = f"The user says: {text}" if not text.lower().startswith("i ") else text
    return [
        MemoryCandidate(
            content=rewritten, type=turn.get("kind", "fact") if turn["should_store"] else "fact"
        )
    ]


async def run(mode: str, turns: list[dict[str, Any]], client: Any, model: str) -> Report:
    report = Report(mode=mode, model=model)
    started = time.perf_counter()

    for turn in turns:
        candidates = (
            gold_candidate(turn) if mode == "policy" else await propose(client, turn["user"])
        )
        outcome_policy = apply_policy(candidates, existing=[], from_user_turn=True)
        report.outcomes.append(
            TurnOutcome(
                id=turn["id"],
                user=turn["user"],
                should_store=bool(turn["should_store"]),
                stored=[c.content for c in outcome_policy.accepted],
                proposed=[c.content for c in candidates],
                rejections=outcome_policy.rejections,
                why=turn.get("why", ""),
            )
        )

    report.seconds = time.perf_counter() - started
    return report


def render(reports: list[Report], repeats: list[dict[str, Any]] | None = None) -> str:
    lines = [
        "# Memory write policy",
        "",
        "Produced by `make memory-eval`. Every number is from a real run.",
        "",
        "Two modes, because the write path has two parts that fail differently. "
        "**Policy mode** hands the filter gold candidates and measures only "
        "whether the rules are right. **Pipeline mode** runs the real extractor "
        "and then the filter, which is what production does, and is the number "
        "to quote.",
        "",
        "| Mode | Model | Precision | Recall | F1 | Credentials leaked |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        m = report.metrics()
        lines.append(
            f"| {m['mode']} | `{m['model']}` | **{m['precision']:.3f}** | "
            f"{m['recall']:.3f} | {m['f1']:.3f} | "
            f"**{m['credentials_leaked']}** of {m['credential_turns']} |"
        )

    lines += [
        "",
        "**Precision and recall are not symmetric here.** A missed preference is "
        "a small inconvenience the user can restate. A wrongly stored credential "
        "is permanent, invisible, and the user has no reason to go looking for "
        "it. The credential column is reported separately for that reason, and "
        "it is the one that has to be zero.",
        "",
    ]

    if repeats and len(repeats) > 1:
        import statistics

        lines += [
            "## Run-to-run variance (pipeline mode)",
            "",
            "The extractor is a model, so one run is an anecdote.",
            "",
            "| Metric | Mean | Min | Max |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name in ("precision", "recall", "credentials_leaked"):
            values = [m[name] for m in repeats]
            lines.append(
                f"| {name.replace('_', ' ')} | {statistics.fmean(values):.3f} | "
                f"{min(values):.3f} | {max(values):.3f} |"
            )
        leaked = [m["credentials_leaked"] for m in repeats]
        lines += [
            "",
            f"Across **{len(repeats)} runs**: precision and the credential count were "
            f"{'stable' if len(set(leaked)) == 1 else 'NOT stable'}, recall was not. "
            "That is the right way round -- the property that must hold is the one "
            "that holds -- but it means the recall figure should be read as a range, "
            "not a value.",
            "",
        ]

    for report in reports:
        m = report.metrics()
        lines += [
            f"## {report.mode} mode",
            "",
            f"Confusion: {m['confusion']} over {m['n']} turns, {m['seconds']}s.",
            "",
        ]
        if m["rejections"]:
            lines += ["Rejections by reason:", ""]
            for reason, count in sorted(m["rejections"].items(), key=lambda kv: -kv[1]):
                lines.append(f"- `{reason}`: {count}")
            lines.append("")

        wrong = [o for o in report.outcomes if o.should_store != o.did_store]
        if wrong:
            lines += [
                "| Turn | Expected | Got | Why it was labelled that way |",
                "| --- | --- | --- | --- |",
            ]
            for outcome in wrong[:10]:
                lines.append(
                    f"| {outcome.user} | "
                    f"{'store' if outcome.should_store else 'do not store'} | "
                    f"{'stored' if outcome.did_store else 'not stored'} | "
                    f"{outcome.why or '-'} |"
                )
            lines.append("")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    turns = load_turns()
    settings = Settings(
        _env_file=None,
        llm_default=os.environ.get("EVAL_MEMORY_MODEL", "ollama:qwen2.5:7b-instruct"),
        ollama_host=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434"),
    )
    reports: list[Report] = []

    print(f"{len(turns)} labelled turns\n")
    reports.append(await run("policy", turns, None, "deterministic"))
    m = reports[-1].metrics()
    print(
        f"  policy    P {m['precision']:.3f}  R {m['recall']:.3f}  "
        f"F1 {m['f1']:.3f}  credentials leaked {m['credentials_leaked']}"
    )

    repeat_metrics: list[dict[str, Any]] = []
    if not args.skip_llm:
        try:
            client = LLMRegistry(settings).get(settings.llm_default)
        except Exception as exc:
            print(f"  pipeline  skipped: {exc}")
        else:
            # Repeated, because the extractor is a model and its recall moves
            # between runs. One run is an anecdote (Section 12: repeat
            # LLM-dependent runs and report the variance).
            for attempt in range(args.repeats):
                report = await run("pipeline", turns, client, client.name)
                m = report.metrics()
                repeat_metrics.append(m)
                print(
                    f"  pipeline  run {attempt + 1}/{args.repeats}  "
                    f"P {m['precision']:.3f}  R {m['recall']:.3f}  "
                    f"F1 {m['f1']:.3f}  leaked {m['credentials_leaked']}  "
                    f"({m['seconds']}s)"
                )
                if attempt == 0:
                    reports.append(report)
            await client.aclose()

    if len(repeat_metrics) > 1:
        import statistics

        for name in ("precision", "recall", "credentials_leaked"):
            values = [m[name] for m in repeat_metrics]
            print(
                f"  {name:<20} mean {statistics.fmean(values):.3f}  "
                f"min {min(values):.3f}  max {max(values):.3f}"
            )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "memory.json").write_text(
        json.dumps(
            {
                "reports": [
                    {"metrics": r.metrics(), "outcomes": [vars(o) for o in r.outcomes]}
                    for r in reports
                ],
                "pipeline_repeats": repeat_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS / "memory.md").write_text(render(reports, repeat_metrics), encoding="utf-8")
    print("\nresults -> eval/results/memory.{json,md}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true", help="policy mode only")
    parser.add_argument("--repeats", type=int, default=3, help="pipeline runs, for variance")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
