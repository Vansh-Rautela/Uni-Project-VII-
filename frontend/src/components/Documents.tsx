import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api, type DocumentRow } from "../lib/api";

const KB = 1024;

function size(bytes: number): string {
  if (bytes < KB) return `${bytes} B`;
  if (bytes < KB * KB) return `${(bytes / KB).toFixed(0)} KB`;
  return `${(bytes / KB / KB).toFixed(1)} MB`;
}

/** Uploaded documents: the corpus every grounded answer is drawn from. */
export function Documents() {
  const [rows, setRows] = useState<DocumentRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      setRows(await api.documents());
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load documents.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function upload(file: File) {
    setBusy(true);
    setError(null);
    try {
      await api.upload(file);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The upload failed.");
    } finally {
      setBusy(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function remove(id: string) {
    try {
      await api.deleteDocument(id);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not delete that document.");
    }
  }

  return (
    <section className="panel panel--scroll">
      <header className="panel__head">
        <h1 className="h2">Documents</h1>
        <p className="muted">
          PDF, DOCX, TXT and Markdown. Each file is chunked and embedded on upload, so
          answers can cite it by page.
        </p>
      </header>

      <div className="toolbar">
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.docx,.txt,.md,.markdown"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void upload(file);
          }}
        />
        {busy && <span className="muted">Ingesting…</span>}
      </div>

      {error && <p className="notice notice--crit">{error}</p>}

      {rows === null ? (
        <p className="muted">Loading…</p>
      ) : rows.length === 0 ? (
        <div className="empty">
          <p className="muted">No documents yet. Upload one to ask questions about it.</p>
        </div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>File</th>
              <th>Pages</th>
              <th>Size</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.id}>
                <td>{row.filename}</td>
                <td className="mono">{row.page_count ?? "—"}</td>
                <td className="mono">{size(row.byte_size)}</td>
                <td>
                  <span className={`pill ${row.status === "ready" ? "pill--ok" : "pill--warn"}`}>
                    {row.status}
                  </span>
                  {row.error && <span className="muted"> {row.error}</span>}
                </td>
                <td>
                  <button className="btn btn--quiet btn--tiny" onClick={() => void remove(row.id)}>
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
