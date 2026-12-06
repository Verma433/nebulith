# ADR-0002: Web UI in React, desktop shell in Tauri

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Nebulith ships as a desktop app for individuals (ADM-1) and as a browser-accessed server for teams (ADM-2). Maintaining two UIs is not affordable. Security matters on shared lab machines.

## Decision

Build one web UI with React, TypeScript and Vite. In desktop mode, embed it in a Tauri 2 shell that starts and supervises the Python control plane. In server mode, the control plane serves the same build as static files.

## Consequences

- One UI codebase for both deployment modes.
- Small installer shell (~10 MB) using the OS webview (WebView2 on Windows, WebKit on macOS/Linux).
- Tauri's capability model restricts what the webview may call.
- Requires a Rust toolchain for desktop builds; UI developers rarely touch Rust.
- Rendering differences between OS webviews must be covered by Playwright tests.

## Alternatives considered

- **Electron:** mature, but ships Chromium (~150 MB) and has a larger attack surface.
- **PySide6 (Qt):** single language, but no browser-based server mode without a second UI.
