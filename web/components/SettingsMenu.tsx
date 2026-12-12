"use client";

import Link from "next/link";
import { useCallback, useEffect, useId, useRef, useState, type RefObject } from "react";
import { GITHUB_URL } from "@/lib/site";
import { applyTheme, readTheme, safeStorage, saveTheme, THEMES, type Theme } from "@/lib/theme";
import { ChevronIcon, GearIcon } from "./icons";

const THEME_LABELS: Record<Theme, string> = { light: "Light", dark: "Dark", system: "System" };

function ThemeControl() {
  // Mounted only when the menu opens, so this reads the saved choice in the browser, never on the server.
  const [theme, setTheme] = useState<Theme>(() => readTheme(safeStorage()));

  function choose(next: Theme) {
    setTheme(next);
    saveTheme(safeStorage(), next);
    applyTheme(document.documentElement, next);
  }

  return (
    <div className="menu-section">
      <div className="menu-label" id="theme-label">Theme</div>
      <div className="segmented" role="group" aria-labelledby="theme-label">
        {THEMES.map((option) => (
          <button key={option} type="button" aria-pressed={theme === option} onClick={() => choose(option)}>
            {THEME_LABELS[option]}
          </button>
        ))}
      </div>
    </div>
  );
}

function MenuPanel({ id, showAbout }: { id: string; showAbout: boolean }) {
  return (
    <div className="menu" id={id} role="dialog" aria-label="Settings">
      <ThemeControl />
      <div className="menu-row">
        <span>Language</span>
        <span className="menu-value">English</span>
      </div>
      <div className="menu-row" aria-disabled="true">
        <span>Send feedback</span>
        <span className="menu-value">Coming soon <ChevronIcon /></span>
      </div>
      {showAbout && <Link className="menu-row mobile-only" href="/about">About ScienceFit</Link>}
      <a className="menu-row mobile-only" href={GITHUB_URL} target="_blank" rel="noopener noreferrer">GitHub</a>
    </div>
  );
}

/** Closes the menu on Escape (focus back on the gear) and on a click or tap outside it. */
function useDismiss(
  open: boolean, close: () => void, box: RefObject<HTMLDivElement | null>, gear: RefObject<HTMLButtonElement | null>,
) {
  useEffect(() => {
    if (!open) return;
    function onKey(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      close();
      gear.current?.focus();
    }
    function onPointer(event: MouseEvent | TouchEvent) {
      if (!box.current?.contains(event.target as Node)) close();
    }
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("touchstart", onPointer);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("touchstart", onPointer);
    };
  }, [open, close, box, gear]);
}

/** `showAbout` false on /about itself: the phone menu then has no About row. */
export function SettingsMenu({ showAbout = true }: { showAbout?: boolean }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const gear = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => setOpen(false), []);
  const panelId = useId();
  useDismiss(open, close, box, gear);

  return (
    <div className="settings" ref={box}>
      <button ref={gear} type="button" className="icon-btn" aria-label="Settings" aria-expanded={open}
        aria-controls={open ? panelId : undefined} onClick={() => setOpen((o) => !o)}>
        <GearIcon />
      </button>
      {open && <MenuPanel id={panelId} showAbout={showAbout} />}
    </div>
  );
}
