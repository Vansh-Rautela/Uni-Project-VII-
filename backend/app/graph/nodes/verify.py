"""Stage 7: verification.

**Phase 1 stub.** The report is emitted with ``status="not_run"`` so nothing
downstream can read an absent check as a passing one. Phase 8 implements
deterministic action read-back and the two grounding checkers.

The one rule already enforced: the response node refuses to claim an action
succeeded unless a tool result says it did.
"""

from __future__ import annotations

from typing import Any

from app.agents.contracts import VerificationReport
from app.graph.deps import GraphDeps
from app.graph.state import AgentState, NodeFn, TraceEvent


def make_verify(deps: GraphDeps) -> NodeFn:
    async def verify(state: AgentState) -> dict[str, Any]:
        ablation = deps.settings.ablation
        if not (ablation.action_verification or ablation.grounding_verification):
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

        state_changes = [r for r in state.tool_results if r.tool == "create_task" and r.ok]
        return {
            "verification_report": VerificationReport(
                status="not_run",
                detail="action read-back and grounding checks arrive in phase 8",
            ),
            "trace": [
                TraceEvent(
                    stage="verify",
                    agent="verification",
                    status="stub",
                    summary=(
                        f"{len(state_changes)} state change(s) would be read back; "
                        "verification is phase 8"
                    ),
                )
            ],
        }

    return verify
