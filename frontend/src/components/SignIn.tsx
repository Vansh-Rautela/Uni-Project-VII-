import { useState, type FormEvent } from "react";
import { ApiError, api, session } from "../lib/api";

/**
 * Sign-in gate.
 *
 * Every panel in this console shows one user's own data, and the server
 * derives that user from the token rather than from anything the page sends.
 * So there is nothing useful to render until a token exists.
 */
export function SignIn({ onSignedIn }: { onSignedIn: () => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const reply =
        mode === "login"
          ? await api.login(email, password)
          : await api.register(email, password);
      session.set(reply.access_token, reply.email);
      onSignedIn();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="signin">
      <form className="card signin__card" onSubmit={submit}>
        <h1 className="h2">{mode === "login" ? "Sign in" : "Create an account"}</h1>
        <p className="muted">
          Documents, tasks and memories are scoped to your account. The server reads
          ownership from your token, never from the page.
        </p>

        <label className="field">
          <span className="label">Email</span>
          <input
            type="email"
            value={email}
            required
            autoComplete="username"
            onChange={(e) => setEmail(e.target.value)}
          />
        </label>

        <label className="field">
          <span className="label">Password</span>
          <input
            type="password"
            value={password}
            required
            minLength={8}
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            onChange={(e) => setPassword(e.target.value)}
          />
          {mode === "register" && <span className="hint">At least 8 characters.</span>}
        </label>

        {error && <p className="notice notice--crit">{error}</p>}

        <button className="btn btn--primary" type="submit" disabled={busy}>
          {busy ? "Working…" : mode === "login" ? "Sign in" : "Create account"}
        </button>

        <button
          type="button"
          className="btn btn--quiet"
          onClick={() => {
            setMode(mode === "login" ? "register" : "login");
            setError(null);
          }}
        >
          {mode === "login" ? "Create an account instead" : "I already have an account"}
        </button>
      </form>
    </div>
  );
}
