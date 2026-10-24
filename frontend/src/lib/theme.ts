/** Theme choice, persisted.
 *
 *  Three states, not two. "System" is the default and stamps nothing on the
 *  root element, so `prefers-color-scheme` decides; an explicit choice stamps
 *  `data-theme`, which the token file defines for both directions so the
 *  choice wins either way.
 */

export type Theme = "system" | "light" | "dark";

const KEY = "grounded.theme";

export function readTheme(): Theme {
  const stored = localStorage.getItem(KEY);
  return stored === "light" || stored === "dark" ? stored : "system";
}

export function applyTheme(theme: Theme): void {
  const root = document.documentElement;
  if (theme === "system") {
    root.removeAttribute("data-theme");
    localStorage.removeItem(KEY);
  } else {
    root.setAttribute("data-theme", theme);
    localStorage.setItem(KEY, theme);
  }
}

/** Apply the stored choice before first paint, from main.tsx. */
export function initTheme(): void {
  applyTheme(readTheme());
}
