import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { AppErrorScreen, ErrorBoundary } from "./components/ErrorBoundary";
import { installGlobalErrorReporting } from "./lib/client-diagnostics";
import { installFocusSource } from "./lib/focusSource";
import "./typography.css";
import "./styles.css";

installGlobalErrorReporting();
// Before the first paint, so a field focused on load is already calm.
installFocusSource();

type RootElement = HTMLElement & {
  __bisqueUltraRoot?: ReturnType<typeof createRoot>;
};

const root = document.getElementById("root") as RootElement | null;
if (!root) {
  throw new Error("Root element not found.");
}

root.__bisqueUltraRoot ??= createRoot(root);

root.__bisqueUltraRoot.render(
  <StrictMode>
    <ErrorBoundary source="react-render" fallback={({ error }) => <AppErrorScreen error={error} />}>
      <App />
    </ErrorBoundary>
  </StrictMode>
);
