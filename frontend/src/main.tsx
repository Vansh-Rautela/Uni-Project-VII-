import { initTheme } from "./lib/theme";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";

initTheme();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
