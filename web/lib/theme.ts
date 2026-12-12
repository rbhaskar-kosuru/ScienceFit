// Theme choice: Light, Dark or System (follows prefers-color-scheme). Saved in localStorage; any storage error
// (blocked, private mode) falls back to System without an error.

export type Theme = "light" | "dark" | "system";

export const THEMES: Theme[] = ["light", "dark", "system"];
export const THEME_KEY = "sciencefit-theme";

function isTheme(value: unknown): value is Theme {
  return value === "light" || value === "dark" || value === "system";
}

/** window.localStorage, or null on the server or when the browser blocks it (reading the property can throw). */
export function safeStorage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function readTheme(storage: Storage | null): Theme {
  try {
    const value = storage?.getItem(THEME_KEY);
    return isTheme(value) ? value : "system";
  } catch {
    return "system";
  }
}

export function saveTheme(storage: Storage | null, theme: Theme): void {
  try {
    storage?.setItem(THEME_KEY, theme);
  } catch {
    // storage blocked: the choice lasts until reload
  }
}

/** Light and Dark set data-theme on <html>; System removes it and the CSS follows prefers-color-scheme. */
export function applyTheme(root: HTMLElement, theme: Theme): void {
  if (theme === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", theme);
}

// Runs in <head> before the page paints, so a saved Light/Dark choice shows without a flash.
export const THEME_SCRIPT =
  `try{var t=localStorage.getItem("${THEME_KEY}");` +
  `if(t==="light"||t==="dark")document.documentElement.setAttribute("data-theme",t)}catch(e){}`;
