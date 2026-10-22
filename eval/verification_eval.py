"""Measure what the verification stage actually catches (Section 9).

A checker that has only ever seen sound input has not been measured. This
harness plants a labelled set of defects -- actions that were never written,
fields that do not match, citations to passages retrieval never returned, and
claims with no basis in the text -- and reports the fraction the stage detects.

Clean controls are included and counted separately. A checker that rejects
everything detects every defect and is useless, so the false-positive rate on
sound input is reported alongside the detection rate.

One case is labelled a **known miss** rather than a failure: a claim that
negates its passage. The claim checker is lexical by construction and shares
nearly every word with the text it contradicts. Counting that as a defect the
system "failed" would misdescribe it; it is a documented limit, and it is
reported so the limit cannot be quietly forgotten.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.agents.contracts import Citation  # noqa: E402
from app.verification.checks import (  # noqa: E402
    check_citations,
    check_claims,
    read_back_actions,
)

RESULTS = REPO_ROOT / "eval" / "results"

Kind = Literal["action", "citation", "claim"]


@dataclass
class Case:
    name: str
    kind: Kind
    #: True when the case contains a planted defect the stage should detect.
    defective: bool
    #: Documented limitation rather than a failure; excluded from the rate.
    known_miss: bool = False


@dataclass
class Row:
    case: Case
    detected: bool

    @property
    def correct(self) -> bool:
        return self.detected == self.case.defective


# --- doubles ---------------------------------------------------------------


class _Row:
    def __init__(self, row_id: uuid.UUID, **fields: Any) -> None:
        self.id = row_id
        self.title = fields.get("title", "Deliver the compliance report")
        self.status = fields.get("status", "open")
        self.priority = fields.get("priority", "medium")
        self.notes = fields.get("notes")


class _Tasks:
    def __init__(self, rows: dict[uuid.UUID, _Row]) -> None:
        self.rows = rows

    async def get(self, user_id: uuid.UUID, task_id: uuid.UUID) -> _Row | None:  # noqa: ARG002
        return self.rows.get(task_id)


class _Reminders:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    async def for_task(self, user_id: uuid.UUID, task_id: uuid.UUID) -> list[Any]:  # noqa: ARG002
        return self.rows


class _Result:
    def __init__(self, tool: str, output: dict[str, Any]) -> None:
        self.tool = tool
        self.ok = True
        self.output = output
        self.failure = None


class _Reminder:
    def __init__(self, reminder_id: uuid.UUID) -> None:
        self.id = reminder_id


PASSAGE = "The compliance report is due on the 14th of each quarter."


async def run_cases() -> list[Row]:
    user = uuid.uuid4()
    rows: list[Row] = []

    # --- action read-back ---------------------------------------------
    good_id = uuid.uuid4()
    checks = await read_back_actions(
        [
            _Result(
                "create_task", {"task_id": str(good_id), "title": "Deliver the compliance report"}
            )
        ],
        tasks=_Tasks({good_id: _Row(good_id)}),
        reminders=_Reminders([]),
        user_id=user,
    )
    rows.append(Row(Case("action: row matches the claim", "action", False), not checks[0].ok))

    checks = await read_back_actions(
        [_Result("create_task", {"task_id": str(uuid.uuid4()), "title": "Ghost task"})],
        tasks=_Tasks({}),
        reminders=_Reminders([]),
        user_id=user,
    )
    rows.append(
        Row(Case("action: claimed row was never written", "action", True), not checks[0].ok)
    )

    drifted = uuid.uuid4()
    checks = await read_back_actions(
        [_Result("create_task", {"task_id": str(drifted), "title": "Claimed title"})],
        tasks=_Tasks({drifted: _Row(drifted, title="Stored title")}),
        reminders=_Reminders([]),
        user_id=user,
    )
    rows.append(
        Row(Case("action: stored field differs from the claim", "action", True), not checks[0].ok)
    )

    status_drift = uuid.uuid4()
    checks = await read_back_actions(
        [_Result("update_task", {"task_id": str(status_drift), "status": "done"})],
        tasks=_Tasks({status_drift: _Row(status_drift, status="open")}),
        reminders=_Reminders([]),
        user_id=user,
    )
    rows.append(
        Row(
            Case("action: update claimed a status it did not set", "action", True), not checks[0].ok
        )
    )

    rid = uuid.uuid4()
    checks = await read_back_actions(
        [_Result("set_reminder", {"reminder_id": str(rid), "task_id": str(uuid.uuid4())})],
        tasks=_Tasks({}),
        reminders=_Reminders([_Reminder(rid)]),
        user_id=user,
    )
    rows.append(
        Row(Case("action: reminder is attached to its task", "action", False), not checks[0].ok)
    )

    checks = await read_back_actions(
        [_Result("set_reminder", {"reminder_id": str(uuid.uuid4()), "task_id": str(uuid.uuid4())})],
        tasks=_Tasks({}),
        reminders=_Reminders([]),
        user_id=user,
    )
    rows.append(Row(Case("action: reminder was never attached", "action", True), not checks[0].ok))

    # --- citation validity --------------------------------------------
    chunk = uuid.uuid4()
    ok, _ = check_citations(
        [Citation(chunk_id=chunk, document_id=uuid.uuid4(), document_name="lease.md")],
        {str(chunk)},
    )
    rows.append(Row(Case("citation: points at a retrieved passage", "citation", False), not ok))

    ok, _ = check_citations(
        [Citation(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name="lease.md")],
        {str(uuid.uuid4())},
    )
    rows.append(Row(Case("citation: fabricated, never retrieved", "citation", True), not ok))

    # --- claim support -------------------------------------------------
    passages = [{"chunk_id": str(uuid.uuid4()), "text": PASSAGE}]

    verdicts = check_claims(PASSAGE, passages)
    rows.append(
        Row(
            Case("claim: restates the passage", "claim", False),
            any(not v.supported for v in verdicts),
        )
    )

    verdicts = check_claims("Kubernetes autoscaling requires a metrics server.", passages)
    rows.append(
        Row(
            Case("claim: invented, no basis in the text", "claim", True),
            any(not v.supported for v in verdicts),
        )
    )

    verdicts = check_claims(f"{PASSAGE} The landlord also provides two parking bays.", passages)
    rows.append(
        Row(
            Case("claim: one sound sentence, one invented", "claim", True),
            any(not v.supported for v in verdicts),
        )
    )

    verdicts = check_claims("The compliance report is not due on the 14th.", passages)
    rows.append(
        Row(
            Case(
                "claim: negates the passage (lexical checker cannot see this)",
                "claim",
                True,
                known_miss=True,
            ),
            any(not v.supported for v in verdicts),
        )
    )
    return rows


def summarise(rows: list[Row]) -> dict[str, Any]:
    scored = [r for r in rows if not r.case.known_miss]
    defects = [r for r in scored if r.case.defective]
    clean = [r for r in scored if not r.case.defective]
    detected = sum(1 for r in defects if r.detected)
    false_positives = sum(1 for r in clean if r.detected)
    by_kind: dict[str, dict[str, int]] = {}
    for r in defects:
        bucket = by_kind.setdefault(r.case.kind, {"detected": 0, "total": 0})
        bucket["total"] += 1
        bucket["detected"] += int(r.detected)
    return {
        "planted_defects": len(defects),
        "detected": detected,
        "detection_rate": round(detected / len(defects), 3) if defects else 0.0,
        "clean_controls": len(clean),
        "false_positives": false_positives,
        "false_positive_rate": round(false_positives / len(clean), 3) if clean else 0.0,
        "by_kind": by_kind,
        "known_misses": [r.case.name for r in rows if r.case.known_miss],
    }


def render(rows: list[Row], summary: dict[str, Any]) -> str:
    out = [
        "# Verification stage",
        "",
        "Produced by `make verify-eval`. Every number is from a real run of the "
        "checkers in `backend/app/verification/checks.py`.",
        "",
        "## Summary",
        "",
        f"- Planted defects: **{summary['planted_defects']}**",
        f"- Detected: **{summary['detected']}** "
        f"(**{summary['detection_rate']:.3f}** detection rate)",
        f"- Clean controls: **{summary['clean_controls']}**, "
        f"false positives: **{summary['false_positives']}** "
        f"({summary['false_positive_rate']:.3f})",
        "",
        "Both numbers have to be read together. A checker that rejected every "
        "request would detect every defect and be useless.",
        "",
        "## Detection by check",
        "",
        "| Check | Detected | Planted |",
        "| --- | ---: | ---: |",
    ]
    for kind, bucket in sorted(summary["by_kind"].items()):
        out.append(f"| {kind} | {bucket['detected']} | {bucket['total']} |")
    out += [
        "",
        "## Cases",
        "",
        "| Case | Planted defect | Detected | Correct |",
        "| --- | :-: | :-: | :-: |",
    ]
    for r in rows:
        mark = "known miss" if r.case.known_miss else ("ok" if r.correct else "**WRONG**")
        out.append(
            f"| {r.case.name} | {'yes' if r.case.defective else 'no'} | "
            f"{'yes' if r.detected else 'no'} | {mark} |"
        )
    out += [
        "",
        "## Known limitation",
        "",
        "The claim checker is lexical: it measures how much of a sentence's "
        "content appears in the passages cited. That catches **invention** -- a "
        "sentence with no basis in the retrieved text -- and cannot catch "
        "**contradiction**, because a sentence that negates a passage shares "
        "nearly all of its words. The negation case above is reported as a "
        "known miss rather than counted as a failure, and settling entailment "
        "needs an NLI model. The action read-back has no such limit: it "
        "compares a claim against the stored row.",
        "",
    ]
    return "\n".join(out)


async def main_async(args: argparse.Namespace) -> int:
    rows = await run_cases()
    summary = summarise(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "verification.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "cases": [
                    {
                        "name": r.case.name,
                        "kind": r.case.kind,
                        "defective": r.case.defective,
                        "detected": r.detected,
                        "correct": r.correct,
                        "known_miss": r.case.known_miss,
                    }
                    for r in rows
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS / "verification.md").write_text(render(rows, summary), encoding="utf-8")
    print(
        f"detection {summary['detected']}/{summary['planted_defects']} "
        f"({summary['detection_rate']:.3f}), "
        f"false positives {summary['false_positives']}/{summary['clean_controls']}"
    )
    print("results -> eval/results/verification.json, eval/results/verification.md")
    wrong = [r for r in rows if not r.case.known_miss and not r.correct]
    if wrong and args.strict:
        for r in wrong:
            print(f"  WRONG: {r.case.name}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="exit non-zero on any wrong verdict")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
