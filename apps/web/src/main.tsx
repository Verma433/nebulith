import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app/app";
import { openExternalLinksInBrowser } from "./features/connection/desktop";
import "./styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("index.html is missing #root");

void openExternalLinksInBrowser();

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
