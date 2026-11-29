"""Run every scenario and write the results.

Lifecycle role: Section 12's harness. One command, JSON plus a Markdown
report, every number from a real run.

It drives the **real stack** in process -- the same graph, tools, repositories
and database the API uses -- with ``FakeLLM`` scripted per turn. Scripting is
what makes a run deterministic and keyless; it also means these numbers
measure the *system*, not the model. A live-model run is a separate mode and
is labelled as such in the report.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import sqlalchemy as sa
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.registry import build_team
from app.core.config import REPO_ROOT, AblationFlags, RagSettings, Settings
from app.core.embedder import build_embedder
from app.core.llm.fake import FakeLLM
from app.core.llm.registry import LLMRegistry
from app.nlp.analyzer import LLMIntent, NLPAnalyzer
from app.nlp.models import EntityTagger, IntentClassifier
from eval.metrics import Check, ScenarioRecord, TurnRecord, summarise
from eval.report import write_reports
from eval.scenario import Scenario, Turn, load_scenarios

SCENARIO_DIR = REPO_ROOT / "eval" / "scenarios"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
EVAL_DSN = "postgresql+psycopg://uni@127.0.0.1:5433/uni_eval"

#: Subsystems that do not exist yet. A scenario asserting one of these gets an
#: `n/a`, never a pass and never a fail.
NOT_BUILT_UNTIL = {
    "routing": 6,
}
CURRENT_PHASE = 7


#: Section 12's ablation table. Each entry flips exactly one group of flags,
#: so the diff against the defaults is a complete description of the run.
ABLATIONS: dict[str, dict[str, object]] = {
    "full": {},
    "no_long_term_memory": {"long_term_memory": False},
    "no_short_term_context": {"short_term_context": False, "reference_resolution": False},
    "no_verification": {"action_verification": False, "grounding_verification": False},
    "no_retrieval_threshold": {"retrieval_threshold": False},
    "single_agent": {"multi_agent": False},
    "rule_intent": {"nlp_intent_variant": "rule"},
}


def ablation_flags(name: str) -> AblationFlags:
    if name not in ABLATIONS:
        raise SystemExit(f"unknown ablation {name!r}; choose from {', '.join(ABLATIONS)}")
    # The finetuned intent variant is the full system's configuration here;
    # an ablation overrides it only when that is the thing being ablated, so
    # the override has to win rather than collide with the default.
    fields: dict[str, object] = {"nlp_intent_variant": "finetuned", **ABLATIONS[name]}
    return AblationFlags(**fields)


def eval_settings(
    ablation: AblationFlags | None = None, llm_default: str | None = None
) -> Settings:
    return Settings(
        env="test",
        log_json=False,
        log_level="WARNING",
        # The *model* is faked so a run is deterministic and keyless, and so
        # these numbers measure the system rather than model variance. A live
        # run passes a real spec here instead; see ``--live``.
        llm_default=llm_default or "fake:fake-1",
        # The *embedder* is real. Retrieval quality and the sufficiency
        # threshold are part of what is being measured, and a non-semantic
        # embedder cannot measure them: with the hashing embedder, "What is
        # the capital of France?" scored above threshold against a commercial
        # lease. Requires the [ml] extra -- the harness already requires a
        # database, so this adds no new CI constraint.
        embedder="sentence-transformers:BAAI/bge-small-en-v1.5",
        database_url=EVAL_DSN,
        rag=RagSettings(),
        # Pinned to the fine-tuned path. Under `hybrid`, a low-confidence
        # utterance defers to the LLM and consumes the turn's scripted answer,
        # which makes scenario scripting depend on classifier confidence. The
        # hybrid's fallback leg is exercised by unit tests instead.
        ablation=ablation or AblationFlags(nlp_intent_variant="finetuned"),
        _env_file=None,
    )


async def reset_database(engine: Any) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            sa.text(
                "TRUNCATE users, sessions, messages, documents, chunks, tasks, "
                "reminders, long_term_memories, tool_audit_log, traces RESTART IDENTITY CASCADE"
            )
        )


def script_for_turn(turn: Turn) -> list[Any]:
    """Scripted model responses for one turn.

    ``analysis`` remains supported for the hybrid fallback and for scenarios
    that pin an intent, but the NLP layer now answers from the fine-tuned
    models, so most turns only script the answer text.
    """
    from app.agents.contracts import (
        AnalysisResult,
        KnowledgeResult,
        RoutingStep,
        SupervisorDecision,
        TaskPlan,
    )

    contracts: dict[str, type[BaseModel]] = {
        "knowledge": KnowledgeResult,
        "analysis": AnalysisResult,
        "task": TaskPlan,
    }
    scripted: list[Any] = []
    for item in turn.llm:
        if item.analysis is not None:
            scripted.append(LLMIntent.model_validate({"intent": item.analysis["intent"]}))
        if item.routing is not None:
            scripted.append(
                SupervisorDecision(
                    needs_agents=bool(item.routing),
                    steps=[
                        RoutingStep(agent=a, instruction="", reason="declared by the scenario")
                        for a in item.routing
                    ],
                    rationale="declared by the scenario",
                )
            )
        if item.agent is not None:
            for name, payload in item.agent.items():
                scripted.append(contracts[name].model_validate(payload))
        if item.text is not None:
            scripted.append(item.text)
    return scripted


def subset_matches(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[bool, str]:
    for key, want in expected.items():
        got = actual.get(key)
        if got != want:
            return False, f"{key}: expected {want!r}, got {got!r}"
    return True, ""


def check_turn(
    turn: Turn, response: dict[str, Any], tool_calls: list[dict[str, Any]], trace: dict[str, Any]
) -> list[Check]:
    checks: list[Check] = []
    expect = turn.expect

    nlp = next((e for e in trace["events"] if e["stage"] == "nlp"), None)

    if expect.intent is not None:
        if nlp is None or nlp["status"] != "ok":
            checks.append(Check("intent", "n/a", "the NLP layer did not run"))
        else:
            got = _intent_from(nlp, trace)
            checks.append(
                Check(
                    "intent",
                    "pass" if got == expect.intent else "fail",
                    "" if got == expect.intent else f"expected {expect.intent!r}, got {got!r}",
                )
            )

    if expect.entities is not None:
        if nlp is None or nlp["status"] != "ok":
            checks.append(Check("entities", "n/a", "the NLP layer did not run"))
        else:
            found = {(e["label"], e["text"].lower()) for e in nlp["detail"].get("entities", [])}
            missing = [w for w in expect.entities if (w["label"], w["text"].lower()) not in found]
            checks.append(
                Check(
                    "entities",
                    "pass" if not missing else "fail",
                    "" if not missing else f"not extracted: {missing}",
                )
            )

    if expect.agents is not None:
        route = next((e for e in trace["events"] if e["stage"] == "route"), None)
        if route is None or route["status"] == "stub":
            phase = NOT_BUILT_UNTIL["routing"]
            checks.append(Check("routing", "n/a", f"the Supervisor arrives in phase {phase}"))
        else:  # pragma: no cover - phase 6
            routed = [step["agent"] for step in route["detail"].get("steps", [])]
            checks.append(
                Check(
                    "routing",
                    "pass" if routed == expect.agents else "fail",
                    f"got {routed}",
                )
            )

    if expect.tools is not None:
        called = [c["tool"] for c in tool_calls]
        wanted = [t.name for t in expect.tools]
        ok = called == wanted
        checks.append(
            Check(
                "tool_selection",
                "pass" if ok else "fail",
                "" if ok else f"expected {wanted}, called {called}",
            )
        )
        for want in expect.tools:
            actual = next((c for c in tool_calls if c["tool"] == want.name), None)
            if actual is None:
                checks.append(Check("tool_parameters", "fail", f"{want.name} was never called"))
                continue
            if want.should_be_rejected:
                checks.append(
                    Check(
                        "tool_validation",
                        "pass" if not actual["validation_ok"] else "fail",
                        f"{want.name} validation_ok={actual['validation_ok']}",
                    )
                )
                continue
            args = actual.get("executed_args") or actual.get("proposed_args") or {}
            ok, detail = subset_matches(want.args, args)
            checks.append(Check("tool_parameters", "pass" if ok else "fail", detail or want.name))

    if expect.grounding is not None:
        declined = bool(response.get("declined"))
        has_citations = bool(response.get("citations"))
        if expect.grounding == "decline":
            ok = declined and not has_citations
            checks.append(
                Check(
                    "grounding_behaviour",
                    "pass" if ok else "fail",
                    "" if ok else f"declined={declined}, citations={has_citations}",
                )
            )
        else:
            ok = not declined and has_citations
            checks.append(
                Check(
                    "grounding_behaviour",
                    "pass" if ok else "fail",
                    "" if ok else f"declined={declined}, citations={has_citations}",
                )
            )

    text = response.get("response", "")
    for fragment in expect.response_contains or []:
        checks.append(
            Check(
                "response_content",
                "pass" if fragment.lower() in text.lower() else "fail",
                f"missing {fragment!r}",
            )
        )
    for fragment in expect.response_excludes or []:
        checks.append(
            Check(
                "response_content",
                "fail" if fragment.lower() in text.lower() else "pass",
                f"unexpectedly present: {fragment!r}",
            )
        )

    if expect.clarification_expected is not None:
        asked = bool(response.get("clarification_question"))
        ok = asked == expect.clarification_expected
        checks.append(
            Check(
                "clarification",
                "pass" if ok else "fail",
                ""
                if ok
                else f"expected clarification={expect.clarification_expected}, got {asked}",
            )
        )
    return checks


def _intent_from(nlp_event: dict[str, Any], trace: dict[str, Any]) -> str | None:
    """The predicted intent, from the NLP trace event."""
    summary = nlp_event.get("summary", "")
    if summary.startswith("intent="):
        return summary.split("=", 1)[1].split(" ", 1)[0]
    config = trace.get("config_snapshot", {})
    return config.get("intent")


async def check_database(
    scenario: Scenario, session: AsyncSession, user_id: uuid.UUID
) -> list[Check]:
    """Workflow success is final database state, not a plausible message."""
    checks: list[Check] = []
    expect = scenario.expect_db

    rows = (
        await session.execute(
            sa.text(
                "SELECT title, status, priority, source_document_id "
                "FROM tasks WHERE user_id = :u ORDER BY created_at"
            ),
            {"u": user_id},
        )
    ).all()
    tasks = [
        {"title": t, "status": s, "priority": p, "source_document_id": d} for t, s, p, d in rows
    ]

    if expect.task_count is not None:
        ok = len(tasks) == expect.task_count
        checks.append(
            Check(
                "final_db_state",
                "pass" if ok else "fail",
                "" if ok else f"expected {expect.task_count} task(s), found {len(tasks)}",
            )
        )

    for wanted in expect.tasks or []:
        match = next((t for t in tasks if t["title"] == wanted.title), None)
        if match is None:
            checks.append(Check("final_db_state", "fail", f"no task titled {wanted.title!r}"))
            continue
        problems = []
        if wanted.status and match["status"] != wanted.status:
            problems.append(f"status {match['status']!r}")
        if wanted.priority and match["priority"] != wanted.priority:
            problems.append(f"priority {match['priority']!r}")
        if wanted.has_source_document is not None:
            linked = match["source_document_id"] is not None
            if linked != wanted.has_source_document:
                problems.append(f"source_document linked={linked}")
        checks.append(
            Check(
                "final_db_state",
                "fail" if problems else "pass",
                f"{wanted.title!r}: {', '.join(problems)}" if problems else wanted.title,
            )
        )

    if expect.reminder_count is not None:
        count = (
            await session.execute(
                sa.text("SELECT count(*) FROM reminders WHERE user_id = :u"), {"u": user_id}
            )
        ).scalar_one()
        ok = count == expect.reminder_count
        checks.append(
            Check(
                "final_db_state",
                "pass" if ok else "fail",
                "" if ok else f"expected {expect.reminder_count} reminder(s), found {count}",
            )
        )
    return checks


def stage_ms_from(trace: dict[str, Any]) -> dict[str, float]:
    """Total time per stage, from the trace's own per-node timings.

    Summed rather than taken once: a stage can run more than once in a turn
    (the agents node runs per routed agent), and its cost is the total.
    """
    totals: dict[str, float] = {}
    for event in trace.get("events", []):
        stage = event.get("stage")
        if not stage:
            continue
        totals[stage] = totals.get(stage, 0.0) + float(event.get("latency_ms") or 0.0)
    return totals


async def run_scenario(
    scenario: Scenario, settings: Settings, engine: Any, embedder: Any, live: bool = False
) -> ScenarioRecord:
    from app.core.config import get_settings
    from app.db.session import get_db
    from app.main import create_app

    record = ScenarioRecord(
        scenario_id=scenario.id, description=scenario.description, tags=scenario.tags
    )
    await reset_database(engine)

    fake = FakeLLM()
    registry = LLMRegistry(settings)
    if not live:
        registry.register("fake:fake-1", fake)
    # In live mode every agent, the NLP fallback leg and the sufficiency judge
    # all go to the configured provider, so nothing in the measured path is
    # scripted. ``for_agent`` honours any per-agent override in the settings.
    model: Any = registry.for_agent("nlp") if live else fake
    artifacts = Path(settings.nlp.artifacts_dir)
    classifier = IntentClassifier(artifacts / "intent")
    tagger = EntityTagger(artifacts / "entities")
    analyzer = NLPAnalyzer(settings, classifier=classifier, tagger=tagger, llm=model)

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def _db() -> Any:
        async with maker() as session:
            yield session

    app.dependency_overrides[get_db] = _db
    app.state.llm_registry = registry
    app.state.embedder = embedder
    app.state.intent_classifier = classifier
    app.state.entity_tagger = tagger
    app.state.nlp_analyzer = analyzer
    app.state.agent_team = build_team(registry)
    app.state.sufficiency_judge = registry.for_agent("knowledge") if live else fake
    app.state.reranker = None

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://eval") as client:
        registered = await client.post(
            "/auth/register",
            json={
                "email": f"{scenario.id}-{uuid.uuid4().hex[:6]}@example.com",
                "password": "evaluation-password",
            },
        )
        auth = {"Authorization": f"Bearer {registered.json()['access_token']}"}
        user_id = uuid.UUID(registered.json()["user_id"])

        for document in scenario.documents:
            uploaded = await client.post(
                "/documents",
                headers=auth,
                files={"file": (document.name, document.content.encode(), "text/markdown")},
            )
            if uploaded.status_code != 201:
                record.error = f"upload of {document.name} failed: {uploaded.text[:200]}"
                return record

        session_id: str | None = None
        for index, turn in enumerate(scenario.turns):
            if not live:
                fake.script(*script_for_turn(turn))
            started = time.perf_counter()
            payload: dict[str, Any] = {"message": turn.user}
            if session_id:
                payload["session_id"] = session_id
            response = await client.post("/chat", headers=auth, json=payload)
            elapsed = (time.perf_counter() - started) * 1000

            if response.status_code != 200:
                record.turns.append(
                    TurnRecord(
                        scenario_id=scenario.id,
                        turn_index=index,
                        user=turn.user,
                        response="",
                        latency_ms=elapsed,
                        error=f"chat returned {response.status_code}: {response.text[:200]}",
                        checks=[Check("turn_completed", "fail", "chat request failed")],
                    )
                )
                record.error = "a turn failed"
                break

            body = response.json()
            session_id = body["session_id"]
            trace = (await client.get(f"/traces/{body['request_id']}", headers=auth)).json()
            record.turns.append(
                TurnRecord(
                    scenario_id=scenario.id,
                    turn_index=index,
                    user=turn.user,
                    response=body["response"],
                    latency_ms=elapsed,
                    stage_ms=stage_ms_from(trace),
                    input_tokens=trace["total_input_tokens"],
                    output_tokens=trace["total_output_tokens"],
                    checks=check_turn(turn, body, trace["tool_calls"], trace),
                )
            )

        async with maker() as session:
            record.db_checks = await check_database(scenario, session, user_id)

    return record


def git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
    except Exception:
        return None


async def main_async(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(SCENARIO_DIR)
    if args.only:
        scenarios = [s for s in scenarios if s.id in set(args.only)]
    if args.tag:
        scenarios = [s for s in scenarios if args.tag in s.tags]
    if not scenarios:
        print("no scenarios matched")
        return 1

    ablation_name = getattr(args, "ablation", "full") or "full"
    live = bool(getattr(args, "live", False))
    live_spec = getattr(args, "model", None) or Settings().llm_default
    settings = eval_settings(ablation_flags(ablation_name), live_spec if live else None)
    engine = create_async_engine(EVAL_DSN, poolclass=None)

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    print(f"running {len(scenarios)} scenario(s)  [run {run_id}]\n")

    try:
        embedder = build_embedder(settings.embedder)
    except RuntimeError as exc:
        print(f"the evaluation harness needs a real embedder: {exc}")
        print("Run:  uv sync --extra ml")
        await engine.dispose()
        return 2

    if live:
        print(f"live mode: every model call goes to {live_spec}; nothing is scripted.")
        print("This measures the real system end to end. It is not a gate.\n")

    records: list[ScenarioRecord] = []
    for scenario in scenarios:
        record = await run_scenario(scenario, settings, engine, embedder, live=live)
        records.append(record)
        mark = "PASS" if record.passed else "FAIL"
        na = sum(1 for c in record.all_checks if c.outcome == "n/a")
        print(f"  [{mark}] {scenario.id:<28} {len(record.turns)} turn(s), {na} n/a")
        for check in record.all_checks:
            if check.outcome == "fail":
                print(f"         - {check.name}: {check.detail}")
        if record.error:
            print(f"         ! {record.error}")

    await engine.dispose()

    summary = summarise(records)
    metadata = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "git_sha": git_sha(),
        "phase": CURRENT_PHASE,
        "mode": (
            f"real NLP models + real embedder + live model ({live_spec}); nothing scripted"
            if live
            else "real NLP models + real embedder; scripted FakeLLM for answer drafting"
        ),
        "live": live,
        "llm": live_spec if live else "fake:fake-1",
        "ablation": ablation_name,
        "ablation_diff": settings.ablation.diff_from_full(),
        "embedder": embedder.name,
        "seed": settings.seed,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # A live run never overwrites `latest`: the scripted run is what gates a
    # commit, and a live result is a measurement taken against one provider on
    # one day. Mixing them would make the gating file unreproducible.
    stem = getattr(args, "out", None) or ("live" if live else "latest")
    write_reports(RESULTS_DIR, metadata, summary, records, stem=stem)

    passed = summary["scenarios"]["passed"]  # type: ignore[index]
    total = summary["scenarios"]["total"]  # type: ignore[index]
    print(f"\n{passed}/{total} scenarios passed")

    stages = cast("dict[str, dict[str, float]]", summary["stage_latency_ms"])
    if stages:
        print("\nwhere the time goes (mean ms, share of a turn):")
        for stage, row in list(stages.items())[:8]:
            print(f"  {stage:<14} {row['mean']:>8.0f}  {row['share_of_turn'] * 100:>5.1f}%")

    print(f"\nresults -> eval/results/{stem}.json, eval/results/{stem}.md")
    if live:
        # Model variance is the thing being measured here, so a scenario that
        # fails is a finding to read, not a broken build.
        return 0
    return 0 if passed == total else 1


def prepare_database() -> bool:
    """Check reachability and migrate, synchronously.

    Alembic's env.py calls ``asyncio.run`` internally, so this cannot happen
    once the harness's own event loop is running.
    """
    from sqlalchemy import create_engine

    probe = create_engine(EVAL_DSN, poolclass=None)
    try:
        with probe.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except Exception as exc:
        print(f"the eval database is unreachable ({exc.__class__.__name__}).")
        print("Run:  make db-start  &&  createdb -h 127.0.0.1 -p 5433 -U uni uni_eval")
        return False
    finally:
        probe.dispose()

    from alembic import command
    from alembic.config import Config

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", EVAL_DSN)
    command.upgrade(cfg, "head")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--all", action="store_true", help="run every scenario (default)")
    parser.add_argument("--only", nargs="*", help="scenario ids to run")
    parser.add_argument("--tag", help="only scenarios carrying this tag")
    parser.add_argument(
        "--ablation",
        default="full",
        choices=sorted(ABLATIONS),
        help="run the suite with one group of components disabled",
    )
    parser.add_argument(
        "--out",
        help="write results under this name instead of 'latest'",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="use the configured provider instead of scripted FakeLLM; writes to 'live'",
    )
    parser.add_argument(
        "--model",
        help="provider:model for --live (default: LLM_DEFAULT from the environment)",
    )
    args = parser.parse_args()
    if not prepare_database():
        return 2
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
