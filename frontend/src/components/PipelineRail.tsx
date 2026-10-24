import { LIFECYCLE, type Stage } from "../lib/lifecycle";
import type { Trace, TraceEvent } from "../lib/api";

/**
 * The trace panel's permanent spine, and the console's signature element.
 *
 * The ten stages are the architecture, so the rail is structure rather than
 * decoration: its order is the request's order, and the connector between
 * rows is what makes the sequence readable at a glance.
 *
 * Idle, it documents the lifecycle. Once a request has run it becomes a
 * readout of *that* request -- per stage: what happened, which agent did it,
 * and how long it took, with the bar scaled against the slowest stage so the
 * shape of the latency is visible without reading a single number.
 */

/** One stage's outcome, folded from every event the trace recorded for it. */
interface StageRun {
  status: string;
  summary: string;
  agent: string | null;
  latencyMs: number;
}

const WORST: Record<string, number> = { ok: 0, stub: 1, skipped: 1, retry: 2, fail: 3, error: 3 };

const STATUS_PILL: Record<string, string> = {
  ok: "pill--ok",
  pass: "pill--ok",
  skipped: "pill--idle",
  stub: "pill--idle",
  not_run: "pill--idle",
  retry: "pill--warn",
  fail: "pill--crit",
  error: "pill--crit",
};

/** A stage can emit several events; the rail shows one row per stage. */
function foldRuns(events: TraceEvent[]): Map<string, StageRun> {
  const runs = new Map<string, StageRun>();
  for (const event of events) {
    const existing = runs.get(event.stage);
    const latency = (existing?.latencyMs ?? 0) + (event.latency_ms ?? 0);
    const worse = !existing || (WORST[event.status] ?? 0) > (WORST[existing.status] ?? 0);
    runs.set(event.stage, {
      status: worse ? event.status : (existing?.status ?? event.status),
      summary: worse ? event.summary : (existing?.summary ?? event.summary),
      agent: event.agent ?? existing?.agent ?? null,
      latencyMs: latency,
    });
  }
  return runs;
}

function StageRow({
  stage,
  index,
  run,
  peakMs,
}: {
  stage: Stage;
  index: number;
  run: StageRun | undefined;
  peakMs: number;
}) {
  const share = run && peakMs > 0 ? Math.max(run.latencyMs / peakMs, 0.015) : 0;
  const ran = run !== undefined;
  return (
    <li className={`stage stage--${stage.state}${ran ? " stage--ran" : ""}`}>
      <div className="stage__gutter" aria-hidden="true">
        <span className="stage__marker mono">{index + 1}</span>
      </div>
      <div className="stage__body">
        <div className="stage__head">
          <span className="stage__name">{stage.name}</span>
          {run ? (
            <span className={`pill ${STATUS_PILL[run.status] ?? "pill--idle"}`}>{run.status}</span>
          ) : (
            <span className="pill pill--ok">built</span>
          )}
        </div>
        <p className="stage__role">{run ? run.summary : stage.role}</p>
        {run && (
          <div className="stage__run">
            {run.agent && <span className="tag tag--idle">{run.agent}</span>}
            <span
              className="stage__bar"
              style={{ "--share": share } as React.CSSProperties}
              aria-hidden="true"
            />
            <span className="stage__ms mono">{Math.round(run.latencyMs)} ms</span>
          </div>
        )}
      </div>
    </li>
  );
}

export function PipelineRail({ trace }: { trace?: Trace | null }) {
  const runs = trace ? foldRuns(trace.events) : null;
  const peakMs = runs ? Math.max(...[...runs.values()].map((r) => r.latencyMs), 1) : 0;
  const built = LIFECYCLE.filter((s) => s.state === "built").length;

  return (
    <aside className="rail rail--right" aria-labelledby="pipeline-heading">
      <header className="rail__head">
        <h4 id="pipeline-heading">Request pipeline</h4>
        <span className="mono rail__count">
          {trace ? `${Math.round(trace.total_latency_ms)} ms` : `${built}/${LIFECYCLE.length} built`}
        </span>
      </header>
      <p className="rail__intro">
        {trace
          ? "The last request, stage by stage. Bars are scaled against the slowest stage."
          : "Every response is reconstructible from these ten stages. Run a request and each one reports what it did, which agent did it, and how long it took."}
      </p>
      <ol className="stages">
        {LIFECYCLE.map((stage, i) => (
          <StageRow
            key={stage.id}
            stage={stage}
            index={i}
            run={runs?.get(stage.id)}
            peakMs={peakMs}
          />
        ))}
      </ol>
      {trace && (
        <footer className="rail__foot mono">
          {trace.total_input_tokens} in / {trace.total_output_tokens} out
        </footer>
      )}
    </aside>
  );
}
