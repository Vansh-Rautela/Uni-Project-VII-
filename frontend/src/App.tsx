import { useEffect, useState } from "react";
import { Chat } from "./components/Chat";
import { Documents } from "./components/Documents";
import { LeftRail } from "./components/LeftRail";
import { Memory } from "./components/Memory";
import { PipelineRail } from "./components/PipelineRail";
import { SignIn } from "./components/SignIn";
import { SystemStatus } from "./components/SystemStatus";
import { Tasks } from "./components/Tasks";
import { TraceView } from "./components/TraceView";
import { onSessionExpired, session, type Trace } from "./lib/api";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/app.css";

export default function App() {
  const [section, setSection] = useState("chat");
  const [signedIn, setSignedIn] = useState(session.signedIn());
  const [traceId, setTraceId] = useState<string | null>(null);
  const [lastTrace, setLastTrace] = useState<Trace | null>(null);

  // A rejected token sends us back to the form rather than leaving a
  // signed-in console that can no longer load anything.
  useEffect(() => onSessionExpired(() => setSignedIn(false)), []);

  if (!signedIn) return <SignIn onSignedIn={() => setSignedIn(true)} />;

  function inspect(requestId: string) {
    setTraceId(requestId);
    setSection("traces");
  }

  return (
    <div className="console">
      <LeftRail
        active={section}
        onSelect={setSection}
        email={session.email()}
        onSignOut={() => {
          session.clear();
          setSignedIn(false);
        }}
      />
      <main className="main">
        {section === "status" && <SystemStatus />}
        {section === "chat" && <Chat onInspectTrace={inspect} onTrace={setLastTrace} />}
        {section === "documents" && <Documents />}
        {section === "tasks" && <Tasks />}
        {section === "memory" && <Memory />}
        {section === "traces" && <TraceView requestId={traceId} />}
      </main>
      <PipelineRail trace={lastTrace} />
    </div>
  );
}
