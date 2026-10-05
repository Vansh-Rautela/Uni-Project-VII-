import { useState } from "react";
import { LeftRail } from "./components/LeftRail";
import { PipelineRail } from "./components/PipelineRail";
import { SystemStatus } from "./components/SystemStatus";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/app.css";

export default function App() {
  const [section, setSection] = useState("status");

  return (
    <div className="console">
      <LeftRail active={section} onSelect={setSection} />
      <main className="main">{section === "status" && <SystemStatus />}</main>
      <PipelineRail />
    </div>
  );
}
