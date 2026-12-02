"use client";

/**
 * Light / dark toggle.
 *
 * Writes `data-theme` on <html>, which both the CSS custom properties and the
 * redefined `dark:` variant key off (see globals.css). With nothing stored the
 * page follows the OS setting; the first click pins a choice.
 *
 * The current theme lives in the DOM and in the OS media query, not in React,
 * so it is read with `useSyncExternalStore` rather than copied into state by an
 * effect. The server snapshot is `null`, which renders the button inert for one
 * frame instead of guessing a theme and flashing the wrong icon.
 */
import { useSyncExternalStore } from "react";

export const THEME_STORAGE_KEY = "adni-explorer-theme";

type Theme = "light" | "dark";

const MEDIA = "(prefers-color-scheme: dark)";

const listeners = new Set<() => void>();

function emit() {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  const query = window.matchMedia(MEDIA);
  query.addEventListener("change", emit);
  return () => {
    listeners.delete(listener);
    query.removeEventListener("change", emit);
  };
}

/** A pinned choice wins; otherwise the OS decides. */
function getSnapshot(): Theme {
  const pinned = document.documentElement.dataset.theme;
  if (pinned === "light" || pinned === "dark") return pinned;
  return window.matchMedia(MEDIA).matches ? "dark" : "light";
}

function getServerSnapshot(): Theme | null {
  return null;
}

function setTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Private browsing or blocked storage: the choice just won't persist.
  }
  emit();
}

export function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
  const next: Theme = theme === "dark" ? "light" : "dark";
  const label = theme === null ? "Toggle theme" : `Switch to ${next} theme`;

  return (
    <button
      type="button"
      onClick={() => setTheme(next)}
      aria-label={label}
      title={theme === null ? undefined : label}
      className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-neutral-200 bg-white/80 text-neutral-600 backdrop-blur transition-colors hover:bg-neutral-100 hover:text-neutral-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-neutral-500 dark:border-neutral-800 dark:bg-neutral-950/80 dark:text-neutral-400 dark:hover:bg-neutral-900 dark:hover:text-neutral-100"
    >
      {theme === "dark" ? <SunIcon /> : <MoonIcon />}
    </button>
  );
}

function SunIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="4.2" stroke="currentColor" strokeWidth="1.8" />
      {[0, 45, 90, 135, 180, 225, 270, 315].map((deg) => (
        <line
          key={deg}
          x1="12"
          y1="2.6"
          x2="12"
          y2="5"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          transform={`rotate(${deg} 12 12)`}
        />
      ))}
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden>
      <path
        d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2Z"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
    </svg>
  );
}
