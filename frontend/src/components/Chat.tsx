import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, api, type ChatReply, type Citation } from "../lib/api";

/**
 * The conversation.
 *
 * Deliberately not token-streamed. The lifecycle verifies an answer at stage
 * 8 and may withhold it -- a drafted answer whose citations do not support it
 * is replaced by a refusal. Streaming tokens as they are drafted would put
 * exactly that text on screen before the check that rejects it, so the
 * response is rendered once it is final. What streams instead is the
 * pipeline: the stage rail shows where the request is while it runs.
 */

interface Entry {
  id: string;
  role: "user" | "assistant";
  text: string;
  citations?: Citation[];
  declined?: boolean;
  clarification?: boolean;
  requestId?: string;
}

export function Chat({ onInspectTrace }: { onInspectTrace: (requestId: string) => void }) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [entries, busy]);

  async function send(event: FormEvent) {
    event.preventDefault();
    const message = draft.trim();
    if (!message || busy) return;

    setEntries((prev) => [...prev, { id: crypto.randomUUID(), role: "user", text: message }]);
    setDraft("");
    setBusy(true);
    setError(null);

    try {
      const reply: ChatReply = await api.chat(message, sessionId);
      setSessionId(reply.session_id);
      setEntries((prev) => [
        ...prev,
        {
          id: reply.request_id,
          role: "assistant",
          text: reply.clarification_question ?? reply.response,
          citations: reply.citations,
          declined: reply.declined,
          clarification: Boolean(reply.clarification_question),
          requestId: reply.request_id,
        },
      ]);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The request failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <header className="panel__head">
        <h1 className="h2">Chat</h1>
        <p className="muted">
          Ask about an uploaded document, or ask for a task. Answers are grounded in
          your documents and cite the passage they came from.
        </p>
      </header>

      <div className="thread" role="log" aria-live="polite">
        {entries.length === 0 && !busy && (
          <div className="empty">
            <p className="muted">
              Nothing yet. Upload a document, then try{" "}
              <em>“add a task for the deadline in it”</em>.
            </p>
          </div>
        )}

        {entries.map((entry) => (
          <article
            key={entry.id}
            className={`bubble bubble--${entry.role}${
              entry.declined ? " bubble--declined" : ""
            }${entry.clarification ? " bubble--asking" : ""}`}
          >
            {entry.clarification && <span className="tag tag--warn">Needs clarification</span>}
            {entry.declined && <span className="tag tag--idle">Declined — no evidence</span>}
            <p className="bubble__text">{entry.text}</p>

            {entry.citations && entry.citations.length > 0 && (
              <ul className="cites">
                {entry.citations.map((c, i) => (
                  <li key={c.chunk_id}>
                    <span className="cites__n mono">[{i + 1}]</span>
                    <span>{c.document_name}</span>
                    {c.page_number != null && <span className="muted"> p.{c.page_number}</span>}
                  </li>
                ))}
              </ul>
            )}

            {entry.requestId && (
              <button
                type="button"
                className="btn btn--quiet btn--tiny"
                onClick={() => onInspectTrace(entry.requestId as string)}
              >
                Inspect trace
              </button>
            )}
          </article>
        ))}

        {busy && (
          <article className="bubble bubble--assistant bubble--pending">
            <p className="bubble__text muted">Working through the pipeline…</p>
          </article>
        )}
        <div ref={endRef} />
      </div>

      {error && <p className="notice notice--crit">{error}</p>}

      <form className="composer" onSubmit={send}>
        <input
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Ask something, or ask for a task"
          aria-label="Message"
          disabled={busy}
        />
        <button className="btn btn--primary" type="submit" disabled={busy || !draft.trim()}>
          Send
        </button>
      </form>
    </section>
  );
}
