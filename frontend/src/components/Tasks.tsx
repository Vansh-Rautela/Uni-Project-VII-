import { useEffect, useState } from "react";
import { ApiError, api, type TaskRow } from "../lib/api";

const PRIORITY: Record<string, string> = {
  urgent: "pill--crit",
  high: "pill--warn",
  medium: "pill--idle",
  low: "pill--idle",
};

function when(value: string | null): string {
  if (!value) return "—";
  return new Date(value).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/** Tasks the agents created, with the provenance that justified each one. */
export function Tasks() {
  const [rows, setRows] = useState<TaskRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .tasks()
      .then(setRows)
      .catch((err: unknown) =>
        setError(err instanceof ApiError ? err.message : "Could not load tasks."),
      );
  }, []);

  return (
    <section className="panel panel--scroll">
      <header className="panel__head">
        <h1 className="h2">Tasks &amp; reminders</h1>
        <p className="muted">
          A task created from a document keeps a link to the passage it came from, so
          every action can be traced back to its evidence.
        </p>
      </header>

      {error && <p className="notice notice--crit">{error}</p>}

      {rows === null ? (
        <p className="muted">Loading…</p>
      ) : rows.length === 0 ? (
        <div className="empty">
          <p className="muted">
            No tasks yet. Ask in chat — <em>“add a task to review the lease by Friday”</em>.
          </p>
        </div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Task</th>
              <th>Status</th>
              <th>Priority</th>
              <th>Due</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.id}>
                <td>
                  {row.title}
                  {row.notes && <div className="muted">{row.notes}</div>}
                </td>
                <td>
                  <span className={`pill ${row.status === "done" ? "pill--ok" : "pill--idle"}`}>
                    {row.status.replace("_", " ")}
                  </span>
                </td>
                <td>
                  <span className={`pill ${PRIORITY[row.priority] ?? "pill--idle"}`}>
                    {row.priority}
                  </span>
                </td>
                <td className="mono">{when(row.due_at)}</td>
                <td>
                  {row.source_chunk_id ? (
                    <span className="tag tag--ok">from a document</span>
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
