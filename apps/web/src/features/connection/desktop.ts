import type { Connection } from "@/lib/api/client";

export async function desktopConnection(): Promise<Connection | null> {
  const { isTauri, invoke } = await import("@tauri-apps/api/core");
  if (!isTauri()) return null;
  return invoke<Connection>("connection");
}

export async function openExternalLinksInBrowser(): Promise<void> {
  const { isTauri } = await import("@tauri-apps/api/core");
  if (!isTauri()) return;
  const { openUrl } = await import("@tauri-apps/plugin-opener");
  document.addEventListener("click", (event) => {
    const link = event.target instanceof Element ? event.target.closest("a[target=_blank]") : null;
    if (!(link instanceof HTMLAnchorElement) || !link.href.startsWith("https://")) return;
    event.preventDefault();
    void openUrl(link.href);
  });
}
