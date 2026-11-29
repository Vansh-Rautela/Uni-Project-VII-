"""Metric computation and the n/a convention.

Lifecycle role: turns per-turn check results into the Section 12 metric table.

A check has three outcomes, not two: ``pass``, ``fail``, and ``n/a`` -- the
last meaning the scenario asserted something whose subsystem does not exist in
this phase. An ``n/a`` is never counted as a pass. Rates are reported with
their denominators so a metric computed over three turns is visibly not a
metric computed over three hundred.
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

Outcome = Literal["pass", "fail", "n/a"]


@dataclass
class Check:
    name: str
    outcome: Outcome
    detail: str = ""


@dataclass
class TurnRecord:
    scenario_id: str
    turn_index: int
    user: str
    response: str
    checks: list[Check] = field(default_factory=list)
    latency_ms: float = 0.0
    #: Per-stage latency from the trace, keyed by stage name. Summed per stage
    #: rather than per node run, so a stage that ran twice reports its total.
    stage_ms: dict[str, float] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


@dataclass
class ScenarioRecord:
    scenario_id: str
    description: str
    tags: list[str]
    turns: list[TurnRecord] = field(default_factory=list)
    db_checks: list[Check] = field(default_factory=list)
    error: str | None = None

    @property
    def all_checks(self) -> list[Check]:
        return [c for t in self.turns for c in t.checks] + self.db_checks

    @property
    def passed(self) -> bool:
        """A scenario passes when nothing failed and it did not error.

        An ``n/a`` does not block a pass -- it means "not yet measurable".
        """
        return self.error is None and all(c.outcome != "fail" for c in self.all_checks)


@dataclass
class Rate:
    passed: int
    total: int
    not_applicable: int = 0

    @property
    def value(self) -> float | None:
        return self.passed / self.total if self.total else None

    def render(self) -> str:
        if not self.total:
            return f"n/a (0 measurable, {self.not_applicable} not yet built)"
        suffix = f", {self.not_applicable} n/a" if self.not_applicable else ""
        return f"{self.value:.0%} ({self.passed}/{self.total}{suffix})"


def rate_for(records: list[ScenarioRecord], check_name: str) -> Rate:
    outcomes = [c.outcome for r in records for c in r.all_checks if c.name == check_name]
    counts = Counter(outcomes)
    measurable = counts["pass"] + counts["fail"]
    return Rate(passed=counts["pass"], total=measurable, not_applicable=counts["n/a"])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = min(round(p * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def stage_latencies(turns: list[TurnRecord]) -> dict[str, dict[str, float]]:
    """Mean and p95 per stage, plus each stage's share of the mean turn.

    A single end-to-end figure cannot say whether a slow turn is slow because
    of routing, retrieval or drafting, and those have different fixes. The
    share column is what makes the answer readable without arithmetic.
    """
    buckets: dict[str, list[float]] = {}
    for turn in turns:
        for stage, ms in turn.stage_ms.items():
            buckets.setdefault(stage, []).append(ms)

    total = statistics.fmean([t.latency_ms for t in turns]) if turns else 0.0
    out: dict[str, dict[str, float]] = {}
    for stage, samples in buckets.items():
        mean = statistics.fmean(samples)
        out[stage] = {
            "mean": round(mean, 1),
            "p95": round(percentile(samples, 0.95), 1),
            # Averaged over every turn, not only the turns the stage ran in,
            # so the shares of a turn add up.
            "share_of_turn": round(mean * len(samples) / len(turns) / total, 3)
            if total and turns
            else 0.0,
            "turns_present": len(samples),
        }
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["mean"]))


def summarise(records: list[ScenarioRecord]) -> dict[str, object]:
    turns = [t for r in records for t in r.turns]
    latencies = [t.latency_ms for t in turns]
    check_names = sorted({c.name for r in records for c in r.all_checks})

    return {
        "scenarios": {
            "total": len(records),
            "passed": sum(1 for r in records if r.passed),
            "errored": sum(1 for r in records if r.error),
        },
        "turns": len(turns),
        "checks": {name: rate_for(records, name).__dict__ for name in check_names},
        "check_rates_rendered": {name: rate_for(records, name).render() for name in check_names},
        "latency_ms": {
            "p50": round(percentile(latencies, 0.5), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "mean": round(statistics.fmean(latencies), 1) if latencies else 0.0,
        },
        "stage_latency_ms": stage_latencies(turns),
        "tokens": {
            "input": sum(t.input_tokens for t in turns),
            "output": sum(t.output_tokens for t in turns),
        },
    }
