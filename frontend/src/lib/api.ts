/** Typed client for the backend. Base URL comes from VITE_API_URL.
 *
 *  Every user-scoped call carries the bearer token. The server derives
 *  ownership from it, so nothing here ever sends a user id.
 */

const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const TOKEN_KEY = "grounded.token";
const EMAIL_KEY = "grounded.email";

export type ComponentStatus = "ok" | "degraded" | "down";

export interface HealthComponent {
  status: ComponentStatus;
  detail: string | null;
  info: Record<string, unknown>;
}

export interface Health {
  status: ComponentStatus;
  version: string;
  components: Record<string, HealthComponent>;
}

export interface Citation {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  score: number;
}

export interface ChatReply {
  request_id: string;
  session_id: string;
  response: string;
  citations: Citation[];
  clarification_question: string | null;
  declined: boolean;
  trace_url: string;
}

export interface DocumentRow {
  id: string;
  filename: string;
  suffix: string;
  byte_size: number;
  page_count: number | null;
  status: string;
  error: string | null;
  created_at: string;
}

export interface TaskRow {
  id: string;
  title: string;
  notes: string | null;
  status: string;
  priority: string;
  due_at: string | null;
  source_document_id: string | null;
  source_chunk_id: string | null;
  created_at: string;
}

export interface MemoryRow {
  id: string;
  content: string;
  mem_type: string;
  confidence: number;
  created_at: string;
  source_session_id: string | null;
  source_message_id: string | null;
  last_used_at: string | null;
}

export interface TraceEvent {
  stage: string;
  agent?: string | null;
  status: string;
  summary: string;
  latency_ms?: number | null;
  detail?: Record<string, unknown> | null;
}

export interface VerificationReport {
  status: "pass" | "fail" | "retry" | "not_run";
  action_checks: string[];
  claim_verdicts: { claim: string; supported: boolean; note: string | null }[];
  grounded: boolean;
  detail: string;
}

export interface Trace {
  request_id: string;
  session_id: string | null;
  raw_input: string;
  final_response: string | null;
  nlp_analysis: Record<string, unknown> | null;
  routing_plan: Record<string, unknown> | null;
  verification_report: VerificationReport | null;
  events: TraceEvent[];
  tool_calls: Record<string, unknown>[];
  total_latency_ms: number;
  total_input_tokens: number;
  total_output_tokens: number;
  created_at: string;
}

export class ApiError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/* --- session -------------------------------------------------------- */

/** Notified when the server rejects our token.
 *
 *  Clearing the token is not enough on its own: without this the app keeps
 *  rendering a signed-in console that can no longer load anything, and the
 *  user is left with an error and no way back to the sign-in form.
 */
const expiryListeners = new Set<() => void>();

export function onSessionExpired(listener: () => void): () => void {
  expiryListeners.add(listener);
  return () => expiryListeners.delete(listener);
}

export const session = {
  token: () => localStorage.getItem(TOKEN_KEY),
  email: () => localStorage.getItem(EMAIL_KEY),
  signedIn: () => Boolean(localStorage.getItem(TOKEN_KEY)),
  set(token: string, email: string) {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(EMAIL_KEY, email);
  },
  clear() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(EMAIL_KEY);
  },
};

/* --- transport ------------------------------------------------------- */

async function request<T>(
  path: string,
  init: RequestInit = {},
  { auth = true }: { auth?: boolean } = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  const token = session.token();
  if (auth && token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(`Can't reach the API at ${BASE}. Is it running? (make api)`);
  }
  if (response.status === 401) {
    session.clear();
    for (const listener of expiryListeners) listener();
    throw new ApiError("Your session expired. Sign in again.", 401);
  }
  if (!response.ok) {
    let detail = `${path} returned ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        // FastAPI returns validation errors as a list. Showing "422" instead
        // of "that is not a valid email address" makes the form unfixable.
        const messages = body.detail
          .map((item) => {
            const entry = item as { msg?: unknown; loc?: unknown[] };
            const field = Array.isArray(entry.loc) ? entry.loc.at(-1) : undefined;
            const message = typeof entry.msg === "string" ? entry.msg : "is invalid";
            return field ? `${String(field)}: ${message}` : message;
          })
          .filter(Boolean);
        if (messages.length > 0) detail = messages.join("; ");
      }
    } catch {
      /* the body was not JSON; the status line is all we have */
    }
    throw new ApiError(detail, response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const get = <T,>(path: string) => request<T>(path);
const post = <T,>(path: string, body: unknown, opts?: { auth?: boolean }) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) }, opts);
const del = <T,>(path: string) => request<T>(path, { method: "DELETE" });

/* --- endpoints ------------------------------------------------------- */

export const api = {
  health: () => request<Health>("/health", {}, { auth: false }),

  register: (email: string, password: string) =>
    post<{ access_token: string; email: string }>(
      "/auth/register",
      { email, password },
      { auth: false },
    ),
  login: (email: string, password: string) =>
    post<{ access_token: string; email: string }>(
      "/auth/login",
      { email, password },
      { auth: false },
    ),

  chat: (message: string, sessionId: string | null) =>
    post<ChatReply>("/chat", { message, session_id: sessionId }),

  documents: () => get<DocumentRow[]>("/documents"),
  deleteDocument: (id: string) => del<void>(`/documents/${id}`),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ document: DocumentRow; chunks: number }>("/documents", {
      method: "POST",
      body: form,
    });
  },

  tasks: () => get<TaskRow[]>("/tasks"),
  memories: () => get<MemoryRow[]>("/memories"),
  deleteMemory: (id: string) => del<void>(`/memories/${id}`),
  forgetAll: () => del<{ deleted: number }>("/memories"),

  // The server hands back a trace_url; the path is /traces/<id>, not
  // under /chat. Constructing it here once got that wrong.
  trace: (requestId: string) => get<Trace>(`/traces/${requestId}`),
};
