import { useEffect, useState } from "react";
import { ApiError, api, type ComponentStatus, type Health } from "../lib/api";

/**
 * Live view of what the backend can actually do right now.
 *
 * The backend reports per component and never collapses a partial state into
 * a single failure, so this view does the same: a missing hosted-provider
 * credential is shown as a working local configuration, not an outage.
 */

const PILL: Record<ComponentStatus, string> = {
  ok: "pill--ok",
  degraded: "pill--warn",
  down: "pill--crit",
};

/** CSS `capitalize` turns "llm" into "Llm". Name components properly instead. */
const COMPONENT_NAME: Record<string, string> = {
  database: "Database",
  embedder: "Embeddings",
  llm: "Language models",
};

const SUMMARY: Record<ComponentStatus, string> = {
  ok: "All components ready.",
  degraded: "Running with reduced capability.",
  down: "A required component is unavailable.",
};

function InfoTable({ info }: { info: Record<string, unknown> }) {
  const rows = Object.entries(info).filter(([, v]) => v !== null && typeof v !== "object");
  const nested = Object.entries(info).filter(([, v]) => v !== null && typeof v === "object");

  return (
    <>
      {rows.length > 0 && (
        <dl className="kv">
          {rows.map(([key, value]) => (
            <div className="kv__row" key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd className="mono">{String(value)}</dd>
            </div>
          ))}
        </dl>
      )}
      {nested.map(([key, value]) => (
        <div className="kv__group" key={key}>
          <span className="label">{key}</span>
          <dl className="kv">
            {Object.entries(value as Record<string, unknown>).map(([k, v]) => (
              <div className="kv__row" key={k}>
                <dt>{k}</dt>
                <dd className="mono">{typeof v === "boolean" ? (v ? "yes" : "no") : String(v)}</dd>
              </div>
            ))}
          </dl>
        </div>
      ))}
    </>
  );
}

export function SystemStatus() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    api
      .health()
      .then((h) => {
        setHealth(h);
        setError(null);
      })
      .catch((e: unknown) => setError(e instanceof ApiError ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  return (
    <section className="view">
      <header className="view__head">
        <div>
          <h1>System status</h1>
          <p className="view__sub">
            {health ? SUMMARY[health.status] : "Checking the backend…"}
          </p>
        </div>
        <div className="row">
          {health && <span className={`pill ${PILL[health.status]}`}>{health.status}</span>}
          <button type="button" className="btn" onClick={load} disabled={loading}>
            {loading ? "Checking…" : "Re-check"}
          </button>
        </div>
      </header>

      {error && (
        <div className="notice notice--crit">
          <strong>{error}</strong>
          <span>Start it with <code className="chip">make api</code>, then re-check.</span>
        </div>
      )}

      {health && (
        <div className="grid">
          {Object.entries(health.components).map(([name, component]) => (
            <article className="card component" key={name}>
              <header className="component__head">
                <h4>{COMPONENT_NAME[name] ?? name}</h4>
                <span className={`pill ${PILL[component.status]}`}>{component.status}</span>
              </header>
              {component.detail && <p className="component__detail">{component.detail}</p>}
              <InfoTable info={component.info} />
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
