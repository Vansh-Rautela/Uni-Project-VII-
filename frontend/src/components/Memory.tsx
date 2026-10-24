import { useCallback, useEffect, useState } from "react";
import { ApiError, api, type MemoryRow } from "../lib/api";

/**
 * Long-term memory, and the controls to remove it.
 *
 * Everything stored is shown. A memory the user cannot see is one they cannot
 * correct, and the write policy exists precisely because the cost of a wrong
 * entry is invisible otherwise.
 */
export function Memory() {
  const [rows, setRows] = useState<MemoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);

  const load = useCallback(async () => {
    try {
      setRows(await api.memories());
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load memories.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function forget(id: string) {
    try {
      await api.deleteMemory(id);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not delete that memory.");
    }
  }

  async function forgetAll() {
    try {
      await api.forgetAll();
      setConfirming(false);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not clear memories.");
    }
  }

  return (
    <section className="panel panel--scroll">
      <header className="panel__head">
        <h1 className="h2">Memory</h1>
        <p className="muted">
          Durable things you have said about yourself. Only statements that pass the
          write policy are stored — never document content, never credentials.
        </p>
      </header>

      {error && <p className="notice notice--crit">{error}</p>}

      {rows && rows.length > 0 && (
        <div className="toolbar">
          {confirming ? (
            <>
              <span className="muted">Delete every stored memory?</span>
              <button className="btn btn--danger btn--tiny" onClick={() => void forgetAll()}>
                Yes, forget everything
              </button>
              <button className="btn btn--quiet btn--tiny" onClick={() => setConfirming(false)}>
                Cancel
              </button>
            </>
          ) : (
            <button className="btn btn--quiet btn--tiny" onClick={() => setConfirming(true)}>
              Forget everything
            </button>
          )}
        </div>
      )}

      {rows === null ? (
        <p className="muted">Loading…</p>
      ) : rows.length === 0 ? (
        <div className="empty">
          <p className="muted">
            Nothing stored. Preferences you state in chat — <em>“I prefer deadlines on
            Mondays”</em> — may be remembered.
          </p>
        </div>
      ) : (
        <ul className="memories">
          {rows.map((row) => (
            <li key={row.id} className="memory">
              <div>
                <span className={`tag ${row.mem_type === "preference" ? "tag--ok" : "tag--idle"}`}>
                  {row.mem_type}
                </span>
                <p className="memory__text">{row.content}</p>
                <p className="muted mono memory__meta">
                  stored {new Date(row.created_at).toLocaleDateString()}
                  {row.source_message_id && " · from a message you sent"}
                </p>
              </div>
              <button className="btn btn--quiet btn--tiny" onClick={() => void forget(row.id)}>
                Forget
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
