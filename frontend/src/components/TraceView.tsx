import { useEffect, useState } from "react";
import { ApiError, api, type Trace } from "../lib/api";

const STATUS_PILL: Record<string, string> = {
  ok: "pill--ok",
  pass: "pill--ok",
  error: "pill--crit",
  fail: "pill--crit",
  skipped: "pill--idle",
  stub: "pill--idle",
  not_run: "pill--idle",
  retry: "pill--warn",
};

/**
 * Stage-by-stage record of one request.
 *
 * This is the panel that makes the rest of the system checkable: what the NLP
 * layer decided, which agents ran, what each tool was asked to do, and what
 * verification concluded.
 */
export function TraceView({ requestId }: { requestId: string | null }) {
  const [trace, setTrace] = useState<Trace | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!requestId) {
      setTrace(null);
      return;
    }
    setTrace(null);
    setError(null);
    api
      .trace(requestId)
      .then(setTrace)
      .catch((err: unknown) =>
        setError(err instanceof ApiError ? err.message : "Could not load that trace."),
      );
  }, [requestId]);

  if (!requestId) {
    return (
      <section className="panel panel--scroll">
        <header className="panel__head">
          <h1 className="h2">Traces</h1>
        </header>
        <div className="empty">
          <p className="muted">
            Send a message in chat, then choose <em>Inspect trace</em> to see how the
            answer was produced.
          </p>
        </div>
      </section>
    );
  }

  const report = trace?.verification_report;

  return (
    <section className="panel panel--scroll">
      <header className="panel__head">
        <h1 className="h2">Trace</h1>
        <p className="muted mono">{requestId}</p>
      </header>

      {error && <p className="notice notice--crit">{error}</p>}
      {!trace && !error && <p className="muted">Loading…</p>}

      {trace && (
        <>
          <dl className="kv">
            <div className="kv__row">
              <dt>request</dt>
              <dd>{trace.raw_input}</dd>
            </div>
            <div className="kv__row">
              <dt>latency</dt>
              <dd className="mono">{trace.total_latency_ms.toFixed(0)} ms</dd>
            </div>
            <div className="kv__row">
              <dt>tokens</dt>
              <dd className="mono">
                {trace.total_input_tokens} in / {trace.total_output_tokens} out
              </dd>
            </div>
          </dl>

          {report && (
            <div className={`notice ${report.status === "pass" ? "notice--ok" : "notice--warn"}`}>
              <strong>Verification: {report.status}</strong>
              <div>{report.detail}</div>
              {report.action_checks.map((line) => (
                <div className="mono" key={line}>
                  {line}
                </div>
              ))}
            </div>
          )}

          <ol className="tstages">
            {trace.events.map((event, i) => (
              <li className="tstage" key={`${event.stage}-${i}`}>
                <div className="tstage__head">
                  <span className="tstage__name mono">{event.stage}</span>
                  {event.agent && <span className="tag tag--idle">{event.agent}</span>}
                  <span className={`pill ${STATUS_PILL[event.status] ?? "pill--idle"}`}>
                    {event.status}
                  </span>
                  {event.latency_ms != null && (
                    <span className="muted mono">{event.latency_ms.toFixed(0)} ms</span>
                  )}
                </div>
                <p className="tstage__summary">{event.summary}</p>
              </li>
            ))}
          </ol>

          {trace.tool_calls.length > 0 && (
            <>
              <h2 className="h3">Tool calls</h2>
              <table className="table">
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Agent</th>
                    <th>Validated</th>
                  </tr>
                </thead>
                <tbody>
                  {trace.tool_calls.map((call, i) => (
                    <tr key={i}>
                      <td className="mono">{String(call.tool_name ?? call.tool ?? "—")}</td>
                      <td>{String(call.agent ?? "—")}</td>
                      <td>
                        <span
                          className={`pill ${call.validation_ok ? "pill--ok" : "pill--crit"}`}
                        >
                          {call.validation_ok ? "accepted" : "rejected"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </>
      )}
    </section>
  );
}
