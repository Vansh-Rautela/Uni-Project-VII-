"""Stage 8: verification and recovery.

**Built in Phase 8.** Three checks run here, all deterministic
(``app.verification.checks``): action read-back against the database, citation
validity against what retrieval actually returned, and lexical claim support.

The status is four-valued on purpose. ``not_run`` is not a pass: a request
whose verification was disabled by an ablation must be distinguishable from
one that was checked and found sound, or the ablation would silently look like
an improvement.

``retry`` is returned only when a state change failed in a way a retry could
fix, and only while attempts remain. The idempotency key is derived from the
request and the step index, and a rejected proposal never claims its key, so
replaying a failed step cannot duplicate a successful one (DECISIONS #85).
"""

from __future__ import annotations

from typing import Any

from app.agents.contracts import VerificationReport
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent
from app.verification.checks import check_citations, check_claims, read_back_actions

#: Tools whose failure a retry could plausibly fix. A schema rejection is the
#: agent's mistake and will fail identically; only an execution error is worth
#: another attempt.
RETRIABLE_TOOLS = frozenset({"create_task", "update_task", "set_reminder"})


def _retrieved_passages(state: AgentState) -> list[dict[str, Any]]:
    for result in reversed(state.tool_results):
        if result.tool == "search_documents" and result.ok and result.output:
            return list(result.output.get("chunks", []))
    return []


def make_verify(deps: GraphDeps) -> NodeFn:
    async def verify(state: AgentState) -> dict[str, Any]:
        ablation = deps.settings.ablation
        check_actions = ablation.action_verification
        check_grounding = ablation.grounding_verification
        if not (check_actions or check_grounding):
            return {
                "verification_report": VerificationReport(
                    status="not_run", detail="verification disabled (ablation)"
                ),
                "trace": [
                    TraceEvent(
                        stage="verify",
                        agent="verification",
                        status="skipped",
                        summary="verification disabled (ablation)",
                    )
                ],
            }

        action_lines: list[str] = []
        actions_ok = True
        if check_actions:
            checks = await read_back_actions(
                state.tool_results,
                tasks=deps.tasks,
                reminders=deps.reminders,
                user_id=deps.user_id,
            )
            action_lines = [c.render() for c in checks]
            actions_ok = all(c.ok for c in checks)

        # --- grounding ---------------------------------------------------
        passages = _retrieved_passages(state)
        knowledge = state.knowledge_result
        answered = bool(knowledge and knowledge.evidence_sufficient and knowledge.answer_draft)
        verdicts = []
        grounded = True
        grounding_notes: list[str] = []
        if check_grounding and answered and knowledge is not None:
            retrieved_ids = {str(p["chunk_id"]) for p in passages}
            citations_ok, citation_problems = check_citations(
                list(knowledge.citations), retrieved_ids
            )
            grounding_notes.extend(citation_problems)
            cited = [
                p
                for p in passages
                if str(p["chunk_id"]) in {str(c.chunk_id) for c in knowledge.citations}
            ] or passages
            verdicts = check_claims(knowledge.answer_draft, cited)
            claims_ok = all(v.supported for v in verdicts)
            if not claims_ok:
                grounding_notes.extend(
                    f"unsupported: {v.claim[:90]}" for v in verdicts if not v.supported
                )
            grounded = citations_ok and claims_ok

        # --- status -------------------------------------------------------
        failed_changes = [
            r
            for r in state.tool_results
            if r.tool in RETRIABLE_TOOLS and not r.ok and r.failure is None
        ]
        attempts = state.verification_attempts
        if failed_changes and attempts < deps.settings.verification.max_retries:
            status = "retry"
            detail = (
                f"{len(failed_changes)} state change(s) failed to execute; "
                f"attempt {attempts + 1} of {deps.settings.verification.max_retries}"
            )
        elif not actions_ok:
            status = "fail"
            detail = "a claimed state change does not match the stored row"
        elif not grounded:
            status = "fail"
            detail = "; ".join(grounding_notes[:3]) or "the answer is not supported by its evidence"
        else:
            status = "pass"
            detail = (
                f"{len(action_lines)} action check(s), {len(verdicts)} claim(s) verified"
                if (action_lines or verdicts)
                else "nothing to verify for this request"
            )

        report = VerificationReport(
            status=status,
            action_checks=action_lines,
            claim_verdicts=verdicts,
            grounded=grounded,
            detail=detail,
        )
        return {
            "verification_report": report,
            "verification_attempts": attempts + 1 if status == "retry" else attempts,
            "trace": [
                TraceEvent(
                    stage="verify",
                    agent="verification",
                    status="ok" if status == "pass" else status,
                    summary=f"{status}: {detail}",
                    detail={
                        "action_checks": action_lines,
                        "grounded": grounded,
                        "unsupported_claims": [v.claim for v in verdicts if not v.supported],
                    },
                )
            ],
        }

    return verify


__all__ = ["RETRIABLE_TOOLS", "make_verify"]
